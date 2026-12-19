from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .foreground_supervision import DEFAULT_GT_AREA_RANGES


class QwenAuxiliaryHead(nn.Module):
    def __init__(
        self,
        model_path: str,
        class_names: Sequence[str],
        loss_weight: float = 0.05,
        max_target_length: int = 1024,
        freeze_qwen: bool = True,
        prompt: Optional[str] = None,
        num_levels: int = 4,
        scale_ranges: Optional[Sequence[Tuple[float, float]]] = None,
        model_dtype: Union[str, torch.dtype] = "bfloat16",
        remove_vision_encoder: bool = True,
        lm_head_chunk_size: int = 64,
    ):
        super().__init__()
        if max_target_length < 2:
            raise ValueError("max_target_length must be at least 2.")
        if lm_head_chunk_size < 1:
            raise ValueError("lm_head_chunk_size must be positive.")

        self.class_names = tuple(class_names)
        self.loss_weight = loss_weight
        self.max_target_length = max_target_length
        self.freeze_qwen = freeze_qwen
        self.num_levels = num_levels
        self.lm_head_chunk_size = lm_head_chunk_size
        self.scale_ranges = tuple(
            scale_ranges
            if scale_ranges is not None
            else DEFAULT_GT_AREA_RANGES
        )
        if len(self.scale_ranges) != self.num_levels:
            raise ValueError(
                f"Expected {self.num_levels} scale ranges, but got "
                f"{len(self.scale_ranges)}."
            )

        if prompt is None:
            categories = ", ".join(self.class_names)
            prompt = (
                "Locate objects represented by the current visual feature "
                f"level that belong to these categories: {categories}. "
                "Output every object exactly as "
                "<ref>category</ref><box>(x1,y1),(x2,y2)</box>. "
                "Use coordinates normalized to the range 0 to 1000. "
                "Output <none> if there are no objects and do not output "
                "any additional text."
            )
        self.prompt = prompt

        try:
            from transformers import AutoTokenizer, Qwen2VLForConditionalGeneration
        except ImportError as error:
            raise ImportError(
                "QwenAuxiliaryHead requires a Transformers version that "
                "provides Qwen2VLForConditionalGeneration."
            ) from error

        if isinstance(model_dtype, str):
            if not hasattr(torch, model_dtype):
                raise ValueError(f"Unsupported model dtype: {model_dtype}.")
            model_dtype = getattr(torch, model_dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )
        if self.tokenizer.eos_token_id is None:
            raise ValueError("The Qwen tokenizer must define an EOS token.")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.qwen = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=model_dtype,
        )
        self.qwen.config.use_cache = False
        self.hidden_size = self.qwen.config.hidden_size

        if remove_vision_encoder:
            self.qwen.visual = None

        if self.freeze_qwen:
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

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_qwen:
            self.qwen.eval()
        return self

    @staticmethod
    def _quantize_box(
        box: torch.Tensor,
        image_width: int,
        image_height: int,
    ) -> List[int]:
        if image_width <= 0 or image_height <= 0:
            raise ValueError("Image width and height must be positive.")
        scales = box.new_tensor(
            [
                1000.0 / image_width,
                1000.0 / image_height,
                1000.0 / image_width,
                1000.0 / image_height,
            ]
        )
        return (box * scales).floor().clamp_(0, 1000).to(torch.int64).tolist()

    def _level_indices(self, gt_instance) -> Tuple[torch.Tensor, ...]:
        boxes = gt_instance.gt_boxes.tensor
        widths = (boxes[:, 2] - boxes[:, 0]).clamp_min(0)
        heights = (boxes[:, 3] - boxes[:, 1]).clamp_min(0)
        box_areas = widths * heights

        level_indices = []
        for lower_bound, upper_bound in self.scale_ranges:
            in_level = (box_areas >= lower_bound) & (box_areas < upper_bound)
            level_indices.append(torch.where(in_level)[0])
        return tuple(level_indices)

    def _build_target(self, gt_instance, instance_indices: torch.Tensor) -> str:
        if instance_indices.numel() == 0:
            return "<none>"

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
            coordinates = self._quantize_box(
                boxes[instance_index],
                image_width,
                image_height,
            )
            records.append((label, instance_index, coordinates))

        records.sort(key=lambda record: (record[0], record[1]))
        target_parts = []
        for label, _, coordinates in records:
            x1, y1, x2, y2 = coordinates
            target_parts.append(
                f"<ref>{self.class_names[label]}</ref>"
                f"<box>({x1},{y1}),({x2},{y2})</box>"
            )
        return "\n".join(target_parts)

    def _build_level_targets(self, gt_instances) -> Tuple[List[str], ...]:
        level_targets = [[] for _ in range(self.num_levels)]
        for gt_instance in gt_instances:
            instance_indices = self._level_indices(gt_instance)
            for level_index, indices in enumerate(instance_indices):
                level_targets[level_index].append(
                    self._build_target(gt_instance, indices)
                )
        return tuple(level_targets)

    def _tokenize_targets(
        self,
        targets: Sequence[str],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        eos_token_id = self.tokenizer.eos_token_id
        if isinstance(eos_token_id, (list, tuple)):
            eos_token_id = eos_token_id[0]

        encoded_targets = []
        for target in targets:
            token_ids = self.tokenizer.encode(
                target,
                add_special_tokens=False,
            )
            token_ids = token_ids[: self.max_target_length - 1]
            encoded_targets.append(token_ids + [eos_token_id])

        target_length = max(len(token_ids) for token_ids in encoded_targets)
        target_ids = torch.full(
            (len(encoded_targets), target_length),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
            device=device,
        )
        target_mask = torch.zeros(
            (len(encoded_targets), target_length),
            dtype=torch.bool,
            device=device,
        )
        for batch_index, token_ids in enumerate(encoded_targets):
            length = len(token_ids)
            target_ids[batch_index, :length] = torch.as_tensor(
                token_ids,
                dtype=torch.long,
                device=device,
            )
            target_mask[batch_index, :length] = True
        return target_ids, target_mask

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
                "QwenAuxiliaryHead and visual features must be on the same device."
            )

        level_targets = self._build_level_targets(gt_instances)
        flat_targets = [
            target
            for targets_per_level in level_targets
            for target in targets_per_level
        ]
        target_ids, target_mask = self._tokenize_targets(flat_targets, device)

        visual_batch = torch.cat(tuple(visual_features), dim=0).to(
            dtype=embedding_layer.weight.dtype
        )
        visual_padding_mask = torch.cat(
            tuple(visual_padding_masks), dim=0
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
        target_labels = target_ids.masked_fill(~target_mask, -100)
        prediction_states = prediction_states.reshape(
            self.num_levels, batch_size, target_length, self.hidden_size
        )
        target_labels = target_labels.reshape(
            self.num_levels, batch_size, target_length
        )
        valid_tokens = target_mask.reshape(
            self.num_levels, batch_size, target_length
        )

        level_losses = []
        for level_index in range(self.num_levels):
            level_states = prediction_states[level_index][
                valid_tokens[level_index]
            ]
            level_labels = target_labels[level_index][
                valid_tokens[level_index]
            ]
            level_loss_sum = level_states.sum() * 0.0
            for chunk_start in range(
                0, level_states.shape[0], self.lm_head_chunk_size
            ):
                chunk_end = chunk_start + self.lm_head_chunk_size
                with torch.autocast(
                    device_type=device.type,
                    dtype=embedding_layer.weight.dtype,
                    enabled=device.type == "cuda",
                ):
                    chunk_logits = self.qwen.lm_head(
                        level_states[chunk_start:chunk_end]
                    )
                level_loss_sum = level_loss_sum + F.cross_entropy(
                    chunk_logits.float(),
                    level_labels[chunk_start:chunk_end],
                    reduction="sum",
                )
            level_losses.append(
                level_loss_sum / level_labels.numel()
            )
        return self.loss_weight * torch.stack(level_losses).sum()


__all__ = ["QwenAuxiliaryHead"]
