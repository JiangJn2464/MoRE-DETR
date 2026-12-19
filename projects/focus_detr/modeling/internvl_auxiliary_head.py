import logging
from typing import List, Optional, Sequence, Tuple, Union

from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from detrex.layers import (
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    generalized_box_iou,
)
from .qwen_auxiliary_head import QwenAuxiliaryHead


DEFAULT_INTERNVL_GT_AREA_RANGES = (
    (0, 1024),
    (512, 9216),
    (4096, float("inf")),
)


class InternVLLocationMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        bottleneck_size: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        if bottleneck_size < 1:
            raise ValueError("bottleneck_size must be positive.")
        self.layers = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_size, 4),
        )

    def forward(self, hidden_states):
        return self.layers(hidden_states).sigmoid()


class InternVLLoRALinear(nn.Module):
    """Frozen linear layer with a trainable low-rank residual."""

    def __init__(
        self,
        linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("LoRA dropout must be in [0, 1).")
        self.linear = linear
        for parameter in self.linear.parameters():
            parameter.requires_grad = False
        self.lora_a = nn.Linear(linear.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, linear.out_features, bias=False)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, inputs):
        base_output = self.linear(inputs)
        lora_inputs = inputs.to(dtype=self.lora_a.weight.dtype)
        update = self.lora_b(self.dropout(self.lora_a(lora_inputs)))
        return base_output + update.to(dtype=base_output.dtype) * self.scaling


class InternVLLoRAMLP1(nn.Module):
    """InternVL's native mlp1 with LoRA on both projection layers."""

    def __init__(
        self,
        native_mlp1: nn.Sequential,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        if len(native_mlp1) != 4:
            raise ValueError("Expected InternVL mlp1 with four modules.")
        if not isinstance(native_mlp1[0], nn.LayerNorm):
            raise TypeError("InternVL mlp1[0] must be LayerNorm.")
        if not isinstance(native_mlp1[1], nn.Linear):
            raise TypeError("InternVL mlp1[1] must be Linear.")
        if not isinstance(native_mlp1[3], nn.Linear):
            raise TypeError("InternVL mlp1[3] must be Linear.")
        self.layer_norm = native_mlp1[0]
        for parameter in self.layer_norm.parameters():
            parameter.requires_grad = False
        self.linear1 = InternVLLoRALinear(
            native_mlp1[1], rank=rank, alpha=alpha, dropout=dropout
        )
        self.activation = native_mlp1[2]
        self.linear2 = InternVLLoRALinear(
            native_mlp1[3], rank=rank, alpha=alpha, dropout=dropout
        )

    def forward(self, inputs):
        inputs = inputs.to(dtype=self.layer_norm.weight.dtype)
        inputs = self.layer_norm(inputs)
        inputs = self.activation(self.linear1(inputs))
        return self.linear2(inputs)


class InternVLSpatialChannelAttention(nn.Module):
    """Model global spatial-channel context within one feature level."""

    def __init__(self, channels: int):
        super().__init__()
        self.spatial_key = nn.Conv2d(channels, 1, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)
        self.channel_projection = nn.Conv2d(channels, channels, kernel_size=1)
        self.spatial_projection = nn.Conv2d(2, 1, kernel_size=1)

    def forward(self, feature, padding_mask):
        feature = feature.masked_fill(padding_mask.unsqueeze(1), 0.0)
        batch_size, channels, height, width = feature.shape
        valid_mask = ~padding_mask.unsqueeze(1)
        valid_count = valid_mask.sum(dim=(2, 3), keepdim=True)

        average_context = feature.sum(dim=(2, 3), keepdim=True) / valid_count.clamp_min(1)
        maximum_context = feature.masked_fill(
            ~valid_mask, torch.finfo(feature.dtype).min
        ).amax(dim=(2, 3), keepdim=True)
        maximum_context = maximum_context.masked_fill(valid_count == 0, 0.0)
        average_weights = average_context.softmax(dim=1).flatten(2).transpose(1, 2)
        maximum_weights = maximum_context.softmax(dim=1).flatten(2).transpose(1, 2)

        spatial_logits = self.spatial_key(feature).flatten(2)
        spatial_logits = spatial_logits.masked_fill(
            padding_mask.flatten(1).unsqueeze(1),
            torch.finfo(spatial_logits.dtype).min,
        )
        spatial_weights = spatial_logits.softmax(dim=-1).transpose(1, 2)
        values = self.value(feature).flatten(2)

        channel_context = torch.bmm(values, spatial_weights).reshape(
            batch_size, channels, 1, 1
        )
        average_map = torch.bmm(average_weights, values).reshape(
            batch_size, 1, height, width
        )
        maximum_map = torch.bmm(maximum_weights, values).reshape(
            batch_size, 1, height, width
        )
        spatial_gate = self.spatial_projection(
            torch.cat((average_map, maximum_map), dim=1)
        ).sigmoid()
        output = feature + self.channel_projection(channel_context) * spatial_gate
        return output.masked_fill(padding_mask.unsqueeze(1), 0.0)


class InternVLHierarchicalSCAM(nn.Module):
    """Progressively propagate high-level semantics to shallow features."""

    def __init__(self, channels: int, num_levels: int):
        super().__init__()
        if num_levels < 2:
            raise ValueError("Hierarchical SCAM requires at least two levels.")
        self.num_levels = num_levels
        self.fusion_layers = nn.ModuleList(
            [
                nn.Conv2d(2 * channels, channels, kernel_size=1)
                for _ in range(num_levels - 1)
            ]
        )
        self.scam_layers = nn.ModuleList(
            [
                InternVLSpatialChannelAttention(channels)
                for _ in range(num_levels - 1)
            ]
        )

    def forward(self, features, padding_masks):
        if len(features) != self.num_levels:
            raise ValueError(f"Expected {self.num_levels} feature levels.")
        if len(padding_masks) != self.num_levels:
            raise ValueError(f"Expected {self.num_levels} padding-mask levels.")

        enhanced = [
            feature.masked_fill(mask.unsqueeze(1), 0.0)
            for feature, mask in zip(features, padding_masks)
        ]
        for level in range(self.num_levels - 2, -1, -1):
            high_level = F.interpolate(
                enhanced[level + 1],
                size=enhanced[level].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            fused = self.fusion_layers[level](
                torch.cat((enhanced[level], high_level), dim=1)
            )
            enhanced[level] = self.scam_layers[level](
                fused, padding_masks[level]
            )
        return tuple(enhanced)


class InternVLFeatureAdapter(nn.Module):
    """Convert DETR feature maps to InternVL's 256-token, 1024-dim format."""

    def __init__(
        self,
        native_mlp1: nn.Sequential,
        in_channels: int = 256,
        num_levels: int = 4,
        output_size: Tuple[int, int] = (32, 32),
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        use_top_down_scam: bool = True,
    ):
        super().__init__()
        if output_size != (32, 32):
            raise ValueError("InternVL adapter requires output_size=(32, 32).")
        self.output_size = output_size
        self.num_levels = num_levels
        self.convs = nn.ModuleList(
            [nn.Conv2d(in_channels, 1024, kernel_size=1) for _ in range(num_levels)]
        )
        self.hierarchical_scam = (
            InternVLHierarchicalSCAM(
                channels=in_channels,
                num_levels=num_levels,
            )
            if use_top_down_scam
            else None
        )
        self.mlp1 = InternVLLoRAMLP1(
            native_mlp1,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
        )

    @staticmethod
    def _pixel_shuffle(inputs):
        batch_size, height, width, channels = inputs.shape
        if height % 2 or width % 2 or channels != 1024:
            raise ValueError("InternVL pixel shuffle expects [B,32,32,1024].")
        inputs = inputs.view(batch_size, height, width // 2, channels * 2)
        inputs = inputs.permute(0, 2, 1, 3).contiguous()
        inputs = inputs.view(batch_size, height // 2, width // 2, channels * 4)
        return inputs.permute(0, 2, 1, 3).contiguous()

    def forward(self, fpn_features, padding_masks):
        if len(fpn_features) != self.num_levels:
            raise ValueError(f"Expected {self.num_levels} feature levels.")
        if len(padding_masks) != self.num_levels:
            raise ValueError(f"Expected {self.num_levels} padding-mask levels.")
        if self.hierarchical_scam is not None:
            fpn_features = self.hierarchical_scam(fpn_features, padding_masks)
        visual_features = []
        visual_masks = []
        for level, (feature, padding_mask) in enumerate(
            zip(fpn_features, padding_masks)
        ):
            feature = feature.masked_fill(padding_mask.unsqueeze(1), 0.0)
            feature = F.interpolate(
                feature, size=self.output_size, mode="bilinear", align_corners=False
            )
            mask = F.interpolate(
                padding_mask.unsqueeze(1).float(),
                size=self.output_size,
                mode="nearest",
            ).to(torch.bool).squeeze(1)
            feature = self.convs[level](feature)
            feature = feature.permute(0, 2, 3, 1).contiguous()
            feature = self._pixel_shuffle(feature)
            mask = F.max_pool2d(mask.float().unsqueeze(1), 2, 2).to(torch.bool).squeeze(1)
            tokens = feature.reshape(feature.shape[0], -1, feature.shape[-1])
            tokens = self.mlp1(tokens)
            tokens = tokens.masked_fill(mask.flatten(1).unsqueeze(-1), 0.0)
            visual_features.append(tokens)
            visual_masks.append(mask.flatten(1))
        return tuple(visual_features), tuple(visual_masks)


class InternVLAuxiliaryHead(QwenAuxiliaryHead):
    def __init__(
        self,
        model_path: str,
        class_names: Sequence[str],
        loss_weight: float = 0.05,
        max_target_length: int = 1024,
        freeze_llm: bool = True,
        prompt: Optional[str] = None,
        num_levels: int = 4,
        supervised_level_indices: Sequence[int] = (0, 1, 2),
        scale_ranges: Optional[Sequence[Tuple[float, float]]] = None,
        model_dtype: Union[str, torch.dtype] = "bfloat16",
        remove_vision_encoder: bool = True,
        lm_head_chunk_size: int = 64,
        location_mlp_dropout: float = 0.1,
        location_mlp_bottleneck_size: int = 512,
        location_l1_loss_weight: float = 5.0,
        location_giou_loss_weight: float = 2.0,
        location_l1_cost_weight: float = 5.0,
        location_giou_cost_weight: float = 2.0,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        use_top_down_scam: bool = True,
    ):
        torch.nn.Module.__init__(self)
        if max_target_length < 2:
            raise ValueError("max_target_length must be at least 2.")
        if lm_head_chunk_size < 1:
            raise ValueError("lm_head_chunk_size must be positive.")
        if location_mlp_dropout < 0.0 or location_mlp_dropout >= 1.0:
            raise ValueError("location_mlp_dropout must be in [0, 1).")
        if location_mlp_bottleneck_size < 1:
            raise ValueError("location_mlp_bottleneck_size must be positive.")
        for weight_name, weight in (
            ("location_l1_loss_weight", location_l1_loss_weight),
            ("location_giou_loss_weight", location_giou_loss_weight),
            ("location_l1_cost_weight", location_l1_cost_weight),
            ("location_giou_cost_weight", location_giou_cost_weight),
        ):
            if weight < 0.0:
                raise ValueError(f"{weight_name} must be non-negative.")

        self.class_names = tuple(class_names)
        self.loss_weight = loss_weight
        self.max_target_length = max_target_length
        self.freeze_llm = freeze_llm
        self.freeze_qwen = freeze_llm
        self.num_levels = num_levels
        self.supervised_level_indices = tuple(supervised_level_indices)
        if not self.supervised_level_indices:
            raise ValueError("At least one InternVL level must be supervised.")
        if len(set(self.supervised_level_indices)) != len(
            self.supervised_level_indices
        ):
            raise ValueError("supervised_level_indices must be unique.")
        for level_index in self.supervised_level_indices:
            if level_index < 0 or level_index >= self.num_levels:
                raise ValueError(
                    f"Supervised level {level_index} is outside the "
                    f"{self.num_levels} feature levels."
                )
        self.num_supervised_levels = len(self.supervised_level_indices)
        self.lm_head_chunk_size = lm_head_chunk_size
        self.location_l1_loss_weight = location_l1_loss_weight
        self.location_giou_loss_weight = location_giou_loss_weight
        self.location_l1_cost_weight = location_l1_cost_weight
        self.location_giou_cost_weight = location_giou_cost_weight
        self.location_mlp_bottleneck_size = location_mlp_bottleneck_size
        self.use_top_down_scam = use_top_down_scam
        self.scale_ranges = tuple(
            scale_ranges
            if scale_ranges is not None
            else DEFAULT_INTERNVL_GT_AREA_RANGES
        )
        if len(self.scale_ranges) != self.num_supervised_levels:
            raise ValueError(
                f"Expected {self.num_supervised_levels} scale ranges, but got "
                f"{len(self.scale_ranges)}."
            )

        if prompt is None:
            categories = ", ".join(self.class_names)
            prompt = (
                "Locate objects represented by the current visual feature "
                f"level that belong to these categories: {categories}. "
                "Output each present category once as "
                "<ref>category</ref>, followed by one <loc> for every "
                "object of that category. "
                "Do not output coordinates or any additional text. "
                "Output <none> if there are no objects and do not output "
                "any additional text."
            )
        self.prompt = prompt

        try:
            from transformers import AutoConfig, AutoModel, AutoTokenizer
            from transformers import modeling_utils as transformers_modeling_utils
        except ImportError as error:
            raise ImportError(
                "InternVLAuxiliaryHead requires Transformers with InternVL "
                "and Qwen3 support."
            ) from error

        if isinstance(model_dtype, str):
            if not hasattr(torch, model_dtype):
                raise ValueError(f"Unsupported model dtype: {model_dtype}.")
            model_dtype = getattr(torch, model_dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        if self.tokenizer.eos_token_id is None:
            raise ValueError("The InternVL tokenizer must define an EOS token.")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_config = AutoConfig.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        # Transformers validates Qwen3's default tensor-parallel plan even when
        # tensor parallelism is unavailable (e.g. PyTorch 2.4). This head uses DDP,
        # so remove the unused plan from this model's config in that environment.
        if getattr(transformers_modeling_utils, "ALL_PARALLEL_STYLES", ()) is None:
            model_config.llm_config.base_model_tp_plan = {}
            logging.getLogger(__name__).warning(
                "Tensor parallelism is unavailable; disabling the unused "
                "InternVL language-model tensor-parallel plan for DDP training."
            )

        internvl = AutoModel.from_pretrained(
            model_path,
            config=model_config,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=model_dtype,
            use_flash_attn=False,
        )
        if not hasattr(internvl, "language_model"):
            raise ValueError(
                "The loaded InternVL model does not expose language_model."
            )

        self.qwen = internvl.language_model
        self.qwen.config.use_cache = False
        self.hidden_size = self.qwen.config.hidden_size

        self.loc_token_id = self._ensure_location_token()
        self.ref_start_token_id = self._get_single_token_id("<ref>")
        self.ref_end_token_id = self._get_single_token_id("</ref>")
        self.location_mlp = InternVLLocationMLP(
            self.hidden_size,
            bottleneck_size=location_mlp_bottleneck_size,
            dropout=location_mlp_dropout,
        )

        if self.hidden_size != 1024:
            raise ValueError(
                "This InternVL adapter currently expects LLM hidden size 1024, "
                f"but got {self.hidden_size}."
            )
        self.feature_adapter = InternVLFeatureAdapter(
            native_mlp1=internvl.mlp1,
            in_channels=256,
            num_levels=num_levels,
            output_size=(32, 32),
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            use_top_down_scam=use_top_down_scam,
        )

        if remove_vision_encoder:
            internvl.vision_model = None
        else:
            raise ValueError(
                "InternVLAuxiliaryHead only supports the language-only "
                "ablation path; set remove_vision_encoder=True."
            )
        del internvl

        if self.freeze_llm:
            for parameter in self.qwen.parameters():
                parameter.requires_grad = False
            self.qwen.eval()

        prompt_input_ids = self.tokenizer(
            self.prompt,
            add_special_tokens=True,
            return_tensors="pt",
        ).input_ids[0]
        if prompt_input_ids.numel() == 0:
            raise ValueError("The prompt must produce at least one token.")
        self.register_buffer(
            "prompt_input_ids",
            prompt_input_ids,
            persistent=False,
        )

    def _ensure_location_token(self) -> int:
        token_ids = self.tokenizer.encode(
            "<loc>",
            add_special_tokens=False,
        )
        if len(token_ids) == 1 and self.tokenizer.convert_ids_to_tokens(token_ids[0]) == "<loc>":
            return token_ids[0]

        previous_vocab_size = len(self.tokenizer)
        box_token_id = self.tokenizer.convert_tokens_to_ids("<box>")
        added_tokens = self.tokenizer.add_special_tokens(
            {"additional_special_tokens": ["<loc>"]}
        )
        token_ids = self.tokenizer.encode(
            "<loc>",
            add_special_tokens=False,
        )
        if len(token_ids) != 1:
            raise ValueError("The InternVL tokenizer must encode <loc> as one token.")
        if added_tokens and len(self.tokenizer) != previous_vocab_size:
            new_token_id = token_ids[0]
            input_embeddings = self.qwen.get_input_embeddings()
            if new_token_id >= input_embeddings.num_embeddings:
                if not hasattr(self.qwen, "resize_token_embeddings"):
                    raise ValueError(
                        "The InternVL language model cannot resize its "
                        "vocabulary for the <loc> token."
                    )
                self.qwen.resize_token_embeddings(len(self.tokenizer))
                input_embeddings = self.qwen.get_input_embeddings()
            if 0 <= box_token_id < input_embeddings.num_embeddings:
                with torch.no_grad():
                    input_embeddings.weight[new_token_id].copy_(
                        input_embeddings.weight[box_token_id]
                    )
            output_embeddings = self.qwen.get_output_embeddings()
            if (
                output_embeddings is not None
                and output_embeddings.weight.data_ptr()
                != input_embeddings.weight.data_ptr()
            ):
                if (
                    0 <= box_token_id < output_embeddings.out_features
                    and new_token_id < output_embeddings.out_features
                ):
                    with torch.no_grad():
                        output_embeddings.weight[new_token_id].copy_(
                            output_embeddings.weight[box_token_id]
                        )
        return token_ids[0]

    def _get_single_token_id(self, token: str) -> int:
        token_ids = self.tokenizer.encode(token, add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(
                f"The InternVL tokenizer must encode {token} as one token."
            )
        return token_ids[0]

    def take_feature_adapter(self):
        feature_adapter = self.feature_adapter
        del self.feature_adapter
        return feature_adapter

    def train(self, mode: bool = True):
        torch.nn.Module.train(self, mode)
        if self.freeze_llm:
            self.qwen.eval()
        return self

    def _build_target(
        self,
        gt_instance,
        instance_indices: torch.Tensor,
    ) -> Tuple[str, List[Tuple[int, torch.Tensor]]]:
        if instance_indices.numel() == 0:
            return "<none>", []

        image_height, image_width = gt_instance.image_size
        labels = gt_instance.gt_classes
        boxes = gt_instance.gt_boxes.tensor
        records = []
        for instance_index in instance_indices.tolist():
            label = int(labels[instance_index])
            if label < 0 or label >= len(self.class_names):
                raise ValueError(
                    f"Class index {label} is outside the configured class names."
                )
            box = boxes[instance_index]
            scale = box.new_tensor(
                [image_width, image_height, image_width, image_height]
            )
            box_cxcywh = box_xyxy_to_cxcywh(box / scale)
            records.append((label, box_cxcywh, instance_index))

        records.sort(
            key=lambda record: (
                record[0],
                float(record[1][1]),
                float(record[1][0]),
                record[2],
            )
        )
        target_records = []
        target_text = ""
        max_target_tokens = self.max_target_length - 1
        record_index = 0
        while record_index < len(records):
            label = records[record_index][0]
            group_end = record_index + 1
            while group_end < len(records) and records[group_end][0] == label:
                group_end += 1
            category_prefix = f"<ref>{self.class_names[label]}</ref>"
            group_text = category_prefix
            group_records = []
            for _, box, _ in records[record_index:group_end]:
                candidate_text = target_text + group_text + "<loc>"
                candidate_length = len(
                    self.tokenizer.encode(
                        candidate_text,
                        add_special_tokens=False,
                    )
                )
                if candidate_length > max_target_tokens:
                    if not group_records:
                        return (
                            target_text if target_text else "<none>",
                            target_records,
                        )
                    target_records.extend(group_records)
                    return target_text + group_text, target_records
                group_text += "<loc>"
                group_records.append((label, box))
            target_text += group_text
            target_records.extend(group_records)
            record_index = group_end
        return target_text if target_text else "<none>", target_records

    def _build_level_targets(
        self,
        gt_instances,
    ) -> Tuple[Tuple[List[str], ...], Tuple[List[List[Tuple[int, torch.Tensor]]], ...]]:
        level_targets = [[] for _ in range(self.num_supervised_levels)]
        level_records = [[] for _ in range(self.num_supervised_levels)]
        for gt_instance in gt_instances:
            instance_indices = self._level_indices(gt_instance)
            for level_index, indices in enumerate(instance_indices):
                target, records = self._build_target(gt_instance, indices)
                level_targets[level_index].append(target)
                level_records[level_index].append(records)
        return tuple(level_targets), tuple(level_records)

    def _compute_text_loss(
        self,
        prediction_states: torch.Tensor,
        target_ids: torch.Tensor,
        text_loss_mask: torch.Tensor,
    ) -> torch.Tensor:
        target_labels = target_ids.masked_fill(~text_loss_mask, -100)
        level_losses = []
        for level_index in range(self.num_supervised_levels):
            level_states = prediction_states[level_index][
                text_loss_mask[level_index]
            ]
            level_labels = target_labels[level_index][
                text_loss_mask[level_index]
            ]
            level_loss_sum = level_states.sum() * 0.0
            if level_labels.numel() == 0:
                level_losses.append(level_loss_sum)
                continue
            for chunk_start in range(
                0, level_states.shape[0], self.lm_head_chunk_size
            ):
                chunk_end = chunk_start + self.lm_head_chunk_size
                with torch.autocast(
                    device_type=level_states.device.type,
                    dtype=self.qwen.get_input_embeddings().weight.dtype,
                    enabled=level_states.device.type == "cuda",
                ):
                    chunk_logits = self.qwen.lm_head(
                        level_states[chunk_start:chunk_end]
                    )
                level_loss_sum = level_loss_sum + F.cross_entropy(
                    chunk_logits.float(),
                    level_labels[chunk_start:chunk_end],
                    reduction="sum",
                )
            level_losses.append(level_loss_sum / level_labels.numel())
        return torch.stack(level_losses).sum()

    def _build_text_loss_mask(
        self,
        target_ids: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        ref_starts = target_ids.eq(self.ref_start_token_id)
        ref_ends = target_ids.eq(self.ref_end_token_id)
        inside_ref = ref_starts.cumsum(dim=1) > ref_ends.cumsum(dim=1)
        category_mask = inside_ref & ~ref_starts
        has_reference = ref_starts.any(dim=1, keepdim=True)

        eos_token_id = self.tokenizer.eos_token_id
        if isinstance(eos_token_id, (list, tuple)):
            eos_token_id = eos_token_id[0]
        none_mask = target_ids.ne(eos_token_id)
        return target_mask & torch.where(
            has_reference,
            category_mask,
            none_mask,
        )

    @torch.no_grad()
    def _match_location_boxes(
        self,
        predicted_boxes: torch.Tensor,
        predicted_labels: torch.Tensor,
        target_labels: torch.Tensor,
        target_boxes: torch.Tensor,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        matches = []
        for label in target_labels.unique(sorted=True):
            predicted_indices = torch.where(predicted_labels == label)[0]
            target_indices = torch.where(target_labels == label)[0]
            if predicted_indices.numel() == 0 or target_indices.numel() == 0:
                continue
            predicted = predicted_boxes[predicted_indices].float()
            target = target_boxes[target_indices].float()
            cost = self.location_l1_cost_weight * torch.cdist(
                predicted,
                target,
                p=1,
            )
            giou = generalized_box_iou(
                box_cxcywh_to_xyxy(predicted),
                box_cxcywh_to_xyxy(target),
            )
            cost = cost + self.location_giou_cost_weight * (1.0 - giou)
            row_indices, column_indices = linear_sum_assignment(
                cost.cpu().numpy()
            )
            if len(row_indices) == 0:
                continue
            matched_predicted = predicted_indices[
                torch.as_tensor(row_indices, device=predicted_boxes.device)
            ]
            matched_targets = target_indices[
                torch.as_tensor(column_indices, device=predicted_boxes.device)
            ]
            matches.append((matched_predicted, matched_targets))
        return matches

    def _compute_location_loss(
        self,
        target_hidden_states: torch.Tensor,
        target_ids: torch.Tensor,
        target_mask: torch.Tensor,
        level_records: Tuple[List[List[Tuple[int, torch.Tensor]]], ...],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        zero = target_hidden_states.sum() * 0.0
        l1_sum = zero
        giou_sum = zero
        target_count = 0
        for level_index in range(self.num_supervised_levels):
            for batch_index, records in enumerate(level_records[level_index]):
                loc_positions = torch.where(
                    target_mask[level_index, batch_index]
                    & target_ids[level_index, batch_index].eq(self.loc_token_id)
                )[0]
                if loc_positions.numel() != len(records):
                    raise RuntimeError(
                        "The number of <loc> tokens does not match the "
                        "number of location targets."
                    )
                if not records:
                    continue
                loc_hidden_states = target_hidden_states[
                    level_index, batch_index, loc_positions
                ]
                location_dtype = next(self.location_mlp.parameters()).dtype
                predicted_boxes = self.location_mlp(
                    loc_hidden_states.to(dtype=location_dtype)
                )
                target_labels = torch.as_tensor(
                    [record[0] for record in records],
                    dtype=torch.long,
                    device=predicted_boxes.device,
                )
                target_boxes = torch.stack(
                    [record[1] for record in records]
                ).to(device=predicted_boxes.device, dtype=predicted_boxes.dtype)
                matches = self._match_location_boxes(
                    predicted_boxes.detach(),
                    target_labels,
                    target_labels,
                    target_boxes.detach(),
                )
                for predicted_indices, target_indices in matches:
                    matched_predicted = predicted_boxes[predicted_indices]
                    matched_targets = target_boxes[target_indices]
                    l1_sum = l1_sum + F.l1_loss(
                        matched_predicted,
                        matched_targets,
                        reduction="sum",
                    )
                    giou_sum = giou_sum + (
                        1.0
                        - torch.diag(
                            generalized_box_iou(
                                box_cxcywh_to_xyxy(matched_predicted),
                                box_cxcywh_to_xyxy(matched_targets),
                            )
                        )
                    ).sum()
                    target_count += len(predicted_indices)
        normalizer = max(target_count, 1)
        return (
            l1_sum / normalizer,
            giou_sum / normalizer,
        )

    def forward(
        self,
        visual_features,
        gt_instances,
        visual_padding_masks,
    ):
        if not self.training:
            return visual_features[0].sum() * 0.0
        if len(visual_features) != self.num_levels:
            raise ValueError(
                f"Expected {self.num_levels} visual feature levels, but got "
                f"{len(visual_features)}."
            )
        if len(visual_padding_masks) != self.num_levels:
            raise ValueError(
                f"Expected {self.num_levels} visual padding-mask levels, "
                f"but got {len(visual_padding_masks)}."
            )

        batch_size = visual_features[0].shape[0]
        visual_length = visual_features[0].shape[1]
        for level_index, visual_tokens in enumerate(visual_features):
            expected_shape = (batch_size, visual_length, self.hidden_size)
            if tuple(visual_tokens.shape) != expected_shape:
                raise ValueError(
                    f"Level {level_index} must have shape {expected_shape}, "
                    f"but got {tuple(visual_tokens.shape)}."
                )
            expected_mask_shape = (batch_size, visual_length)
            if tuple(visual_padding_masks[level_index].shape) != expected_mask_shape:
                raise ValueError(
                    f"Level {level_index} padding mask must have shape "
                    f"{expected_mask_shape}, but got "
                    f"{tuple(visual_padding_masks[level_index].shape)}."
                )
        if len(gt_instances) != batch_size:
            raise ValueError(
                f"Expected {batch_size} GT instance groups, but got "
                f"{len(gt_instances)}."
            )

        device = visual_features[0].device
        embedding_layer = self.qwen.get_input_embeddings()
        if embedding_layer.weight.device != device:
            raise RuntimeError(
                "InternVLAuxiliaryHead and visual features must be on the "
                "same device."
            )

        level_targets, level_records = self._build_level_targets(gt_instances)
        flat_targets = [
            target
            for targets_per_level in level_targets
            for target in targets_per_level
        ]
        target_ids, target_mask = self._tokenize_targets(flat_targets, device)

        supervised_visual_features = tuple(
            visual_features[level_index]
            for level_index in self.supervised_level_indices
        )
        supervised_padding_masks = tuple(
            visual_padding_masks[level_index]
            for level_index in self.supervised_level_indices
        )
        visual_batch = torch.cat(
            supervised_visual_features, dim=0
        ).to(dtype=embedding_layer.weight.dtype)
        visual_padding_mask = torch.cat(
            supervised_padding_masks, dim=0
        )
        num_sequences = visual_batch.shape[0]
        prompt_ids = self.prompt_input_ids.to(device).unsqueeze(0).expand(
            num_sequences, -1
        )
        prompt_embeddings = embedding_layer(prompt_ids)
        target_embeddings = embedding_layer(target_ids)

        inputs_embeds = torch.cat(
            [prompt_embeddings, visual_batch, target_embeddings],
            dim=1,
        )
        prompt_mask = torch.ones_like(prompt_ids, dtype=torch.bool)
        visual_mask = ~visual_padding_mask
        attention_mask = torch.cat(
            [prompt_mask, visual_mask, target_mask],
            dim=1,
        )

        with torch.autocast(
            device_type=device.type,
            dtype=embedding_layer.weight.dtype,
            enabled=device.type == "cuda",
        ):
            outputs = self.qwen.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            hidden_states = outputs.last_hidden_state
            prefix_length = prompt_embeddings.shape[1] + visual_length
            target_length = target_ids.shape[1]
            prediction_states = hidden_states[
                :, prefix_length - 1 : prefix_length + target_length - 1, :
            ]
        prediction_states = prediction_states.reshape(
            self.num_supervised_levels,
            batch_size,
            target_length,
            self.hidden_size,
        )
        target_ids = target_ids.reshape(
            self.num_supervised_levels, batch_size, target_length
        )
        target_mask = target_mask.reshape(
            self.num_supervised_levels, batch_size, target_length
        )
        flat_text_loss_mask = self._build_text_loss_mask(
            target_ids.flatten(0, 1),
            target_mask.flatten(0, 1),
        )
        text_loss_mask = flat_text_loss_mask.reshape_as(target_mask)
        target_hidden_states = hidden_states[
            :, prefix_length : prefix_length + target_length, :
        ].reshape(
            self.num_supervised_levels,
            batch_size,
            target_length,
            self.hidden_size,
        )

        text_loss = self._compute_text_loss(
            prediction_states,
            target_ids,
            text_loss_mask,
        )
        location_l1_loss, location_giou_loss = self._compute_location_loss(
            target_hidden_states,
            target_ids,
            target_mask,
            level_records,
        )
        return self.loss_weight * (
            text_loss
            + self.location_l1_loss_weight * location_l1_loss
            + self.location_giou_loss_weight * location_giou_loss
        )


__all__ = ["InternVLAuxiliaryHead"]
