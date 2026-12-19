import torch.nn.functional as F
import torch
import copy
import math
from types import SimpleNamespace
import torch.nn as nn
from detrex.layers import (
    FFN,
    MLP,
    BaseTransformerLayer,
    MultiheadAttention,
    MultiScaleDeformableAttention,
    TransformerLayerSequence,
    get_sine_pos_embed,
)
from detrex.utils import inverse_sigmoid
from .transformer_layer import Focus_DETR_BaseTransformerLayer

class LinearRouter(nn.Module):
    def __init__(self, config, out_dim=1):
        super().__init__()
        self.config = config
        self.router = nn.Linear(config.hidden_size, out_dim, bias=False)
        self.router.weight.data.normal_(mean=0.0, std=config.initializer_range)
        
    def forward(self, x):
        return self.router(x)
    
    
class MLPRouter(nn.Module):
    def __init__(self, config, out_dim=1):
        super().__init__()
        # Linear(256,128) -> GELU -> → Linear(128,1)
        self.config = config
        self.router = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size * 2, bias=False),
            nn.GELU(),
            nn.Linear(config.hidden_size * 2, out_dim, bias=False)
        )
        for layer in self.router:
            if isinstance(layer, nn.Linear):
                layer.weight.data.normal_(mean=0.0, std=config.initializer_range)
    
    def forward(self, x):
        return self.router(x)
    
class GatingRouter(nn.Module):
    """MoR 递归门控路由（expert-choice，per-step）。

    用一个小 MLPRouter 在【当前演化的隐状态】上直接输出每个 token 的路由 logit
    。Encoder 将其与分类不确定性融合后决定哪些 token 继续递归；原始 logit 的
    sigmoid 仍单独作为 gated residual 的更新门控。

    训练方式（无 ground-truth 难度标签）：
        - 主监督 = 检测 loss 经门控残差 H_out = g·H_cur + (1-g)·H_sel 回流的隐式
          梯度：这一整块的更新能降 loss → 推高 g；没用 → 压低 g。
        - 稳定性靠两个零成本机制：
          (a) gate_bias 正初始化 → 初期 g≈0.9，让递归块先被用起来、拿到梯度，
              破解「块未训好→被 g→0 关掉→永远训不到」的冷启动死锁；
          (b) 训练期 noisy top-k → 只给「选择」加高斯噪声做探索，避免过早锁死
              同一批 token（top-k 不可导，只有被选中的 token 拿得到门控梯度）。
        - 固定容量漏斗天然均衡算力，故无需 MoE 的 load-balance loss。

    返回:
        route_logit : [B, M]  未过 sigmoid 的原始路由 logit。
    """
    def __init__(
        self,
        embed_dim: int = 256,
        initializer_range: float = 0.02,
        gate_bias_init: float = 2.0,   # sigmoid(2.0)≈0.88，暖启动
        noise_std: float = 1.0,        # 选择探索噪声(logit 空间)，eval 关闭
    ):
        super().__init__()
        router_config = SimpleNamespace(
            hidden_size=embed_dim, initializer_range=initializer_range
        )
        self.router = MLPRouter(router_config, out_dim=1)
        # 可学 gate_bias：替代旧温度参数，正初始化做暖启动
        self.gate_bias = nn.Parameter(torch.tensor(float(gate_bias_init)))
        self.noise_std = noise_std

    def forward(self, query):
        # query : [B, M, C] 当前存活 token 的隐状态
        route_logit = self.router(query).squeeze(-1) + self.gate_bias  # [B, M]
        return route_logit

    def select_logit(self, routing_score):
        """训练期仅给选择分数加高斯噪声；eval 期原样返回。"""
        if self.training and self.noise_std > 0:
            return routing_score + torch.randn_like(routing_score) * self.noise_std
        return routing_score

class FOCUS_DETRTransformerEncoder(TransformerLayerSequence):
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        feedforward_dim: int = 1024,
        attn_dropout: float = 0.1,
        ffn_dropout: float = 0.1,
        num_layers: int = 4,  # 定义的transformer block数量
        post_norm: bool = False,
        num_feature_levels: int = 4,
        max_depth: int = 6,  # 定义的经过最多transformer block的数量
        router_uncertainty_weight: float = 1.0,
        router_uncertainty_top_m: int = 3,
        router_norm_eps: float = 1e-6,
    ):
        super(FOCUS_DETRTransformerEncoder, self).__init__(
            transformer_layers=Focus_DETR_BaseTransformerLayer(
                attn=[
                    MultiheadAttention(
                        embed_dim=embed_dim,
                        num_heads=num_heads,
                        attn_drop=attn_dropout,
                        batch_first=True,
                    ),
                    MultiScaleDeformableAttention(
                        embed_dim=embed_dim,
                        num_heads=num_heads,
                        dropout=attn_dropout,
                        batch_first=True,
                        num_levels=num_feature_levels,
                    ),
                ],
                ffn=FFN(
                    embed_dim=embed_dim,
                    feedforward_dim=feedforward_dim,
                    output_dim=embed_dim,
                    num_fcs=2,
                    ffn_drop=ffn_dropout,
                ),
                norm=nn.LayerNorm(embed_dim),
                operation_order=("OESM", "encoder_cross_attn", "norm", "ffn", "norm"),
            ),
            num_layers=num_layers,
        )
        self.embed_dim = self.layers[0].embed_dim
        self.pre_norm = self.layers[0].pre_norm
        self.max_depth = max_depth
        if router_uncertainty_weight < 0:
            raise ValueError("router_uncertainty_weight must be non-negative")
        if router_uncertainty_top_m <= 0:
            raise ValueError("router_uncertainty_top_m must be positive")
        if router_norm_eps <= 0:
            raise ValueError("router_norm_eps must be positive")
        self.router_uncertainty_weight = router_uncertainty_weight
        self.router_uncertainty_top_m = router_uncertainty_top_m
        self.router_norm_eps = router_norm_eps
        self.enhance_MCSP = None  # 外部(focus_detr.py)接入共享分类头
        self.gating_router = GatingRouter(embed_dim=embed_dim)
        self.router_print_interval = 400
        self.router_train_step = 0
        if post_norm:
            self.post_norm_layer = nn.LayerNorm(self.embed_dim)
        else:
            self.post_norm_layer = None

    def _classification_uncertainty(self, class_logits):
        probabilities = class_logits.float().sigmoid()
        probabilities = probabilities.clamp(
            min=self.router_norm_eps, max=1.0 - self.router_norm_eps
        )
        binary_entropy = -(
            probabilities * probabilities.log()
            + (1.0 - probabilities) * torch.log1p(-probabilities)
        ) / math.log(2.0)
        top_m = min(self.router_uncertainty_top_m, binary_entropy.size(-1))
        return binary_entropy.topk(top_m, dim=-1).values.mean(dim=-1).detach()

    def _routing_score(self, route_logit, uncertainty=None):
        route_logit_float = route_logit.float()
        route_mean = route_logit_float.mean(dim=1, keepdim=True)
        route_variance = route_logit_float.var(dim=1, keepdim=True, unbiased=False)
        normalized_route = (route_logit_float - route_mean) * torch.rsqrt(
            route_variance + self.router_norm_eps
        )
        if uncertainty is None:
            return normalized_route
        return normalized_route + self.router_uncertainty_weight * uncertainty

    def forward(
        self,
        backbone_mask_prediction, # [B, N] 所有Token的主干前景得分图
        focus_token_nums,  # [B], batch内每张图真实有效的前景数量
        foreground_inds,   # [B, K]
        reference_points,  # [B, N, 4, 2]
        query,             # 原始多尺度特征, [B, N, 256]
        key,               # 原始多尺度特征, [B, N, 256]
        value,             # 原始多尺度特征, [B, N, 256]
        query_pos=None,    # 全部token正弦位置编码, [B, N, 256]
        key_pos=None,      # padding空白像素
        attn_masks=None,
        query_key_padding_mask=None,
        key_padding_mask=None,
        **kwargs,
    ):
        B_, N_, S_, P_ = reference_points.shape
        ori_reference_points = reference_points #copy完整参考坐标
        ori_pos = query_pos # copy完整位置编码
        output=query        # copy保存全局完整特征

        first_layer = self.layers[0]           # block A
        recursion_layers = self.layers[1:-1]   # [block B, block C, ...] 共享参数的递归块
        end_layer = self.layers[-1]            # block D

        # Block A：ForegroundTokenChoice 选出的 0.5 前景 token 进入 A 
        # foreground_inds: [B, K]，K = foreground_topk（单一索引集）
        query = torch.gather(output, 1, foreground_inds.unsqueeze(-1).repeat(1, 1, output.size(-1)))      # [B, K, 256]
        query_pos = torch.gather(ori_pos, 1, foreground_inds.unsqueeze(-1).repeat(1, 1, ori_pos.size(-1)))# [B, K, 256]
        # 当前 K 个 token 对应的 FTS 前景得分 [B, K]
        foreground_pre_layer = torch.gather(backbone_mask_prediction, 1, foreground_inds) # [B, K]
        # 可变形注意力参考点（同一批前景位置，后续递归复用）
        reference_points = torch.gather(
            ori_reference_points.view(B_, N_, -1), 1,
            foreground_inds.unsqueeze(-1).repeat(1, 1, S_ * P_)
        ).view(B_, -1, S_, P_)

        score_tgt = torch.ones_like(foreground_pre_layer).unsqueeze(-1)  # [B, K, 1]
        query = first_layer(
            foreground_pre_layer,
            score_tgt,
            query,
            key,
            value,
            query_pos=query_pos,
            attn_masks=attn_masks,
            query_key_padding_mask=query_key_padding_mask,
            key_padding_mask=key_padding_mask,
            reference_points=reference_points,
            **kwargs,
        )

        # ============ 递归部分：expert-choice 漏斗 ============
        # query: 前景子空间隐状态 [B, K, C]，全程只在这 K 个前景 token 上操作
        C_dim = query.size(-1) # 256
        K = query.size(1)      # 数量
        # recursion_times = 最多递归几档
        recursion_times = (self.max_depth - 2) // (self.num_layers - 2)

        # active_idx: 当前还在递归的 token 在 K 维中的位置 [B, M]，初始为全部 K 个
        active_idx = torch.arange(K, device=query.device).unsqueeze(0).expand(B_, K)
        router_gate_stats = []

        def _gather_tokens(x, idx):
            # x: [B, K, D] -> [B, M, D]；idx: [B, M]
            return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))

        def _gather_ref(x, idx):
            # x: [B, K, S, P] -> [B, M, S, P]
            M = idx.size(1)
            return torch.gather(x.reshape(B_, -1, S_ * P_), 1,
                                idx.unsqueeze(-1).expand(-1, -1, S_ * P_)).view(B_, M, S_, P_)

        for recursion_idx in range(recursion_times):
            active_count = active_idx.size(1)
            # 1) 取当前存活 token 的隐状态与辅助量
            H_act = _gather_tokens(query, active_idx)                       # [B, active_count, C]
            pos_act = _gather_tokens(query_pos, active_idx)                 # [B, active_count, C]
            fts_act = torch.gather(foreground_pre_layer, 1, active_idx)      # [B, active_count]
            ref_act = _gather_ref(reference_points, active_idx)             # [B, active_count, S, P]

            # 2) 联合路由：MLP 先验重要性 + 共享分类头的 top-m 二值熵不确定性
            route_logit = self.gating_router(H_act)                     # [B, active_count]
            if self.router_uncertainty_weight == 0.0:
                routing_score = self._routing_score(route_logit)
            else:
                class_logits = self.enhance_MCSP[0](H_act)              # [B, active_count, num_classes]
                uncertainty = self._classification_uncertainty(class_logits)
                routing_score = self._routing_score(route_logit, uncertainty)

            # 3) 指数漏斗：容量固定 → 算力天然均衡（无需 MoE load-balance）
            # capacity = math.ceil(K * (recursion_times - recursion_idx) / recursion_times)
            # capacity = min(capacity, active_count)
            # 指数漏斗：
            capacity = max(1, math.ceil(active_count * 0.6))

            # expert-choice：训练期仅对选择分数加噪；门控仍用原始 route_logit
            selection_score = self.gating_router.select_logit(routing_score)
            sel = torch.topk(selection_score, capacity, dim=1)[1]      # [B, capacity]，索引到 active_count 维

            # 4) gather 被选中的 token（继续递归的）
            H_sel = _gather_tokens(H_act, sel)                          # [B, capacity, C_dim]
            pos_sel = _gather_tokens(pos_act, sel)
            fts_sel = torch.gather(fts_act, 1, sel)                     # [B, capacity]
            ref_sel = _gather_ref(ref_act, sel)
            routing_score_sel = torch.gather(routing_score, 1, sel)    # [B, capacity]
            # 门控值 g = sigmoid(无噪 logit)，被选中 token 采纳更新的强度
            g_sel = torch.gather(route_logit, 1, sel).sigmoid().unsqueeze(-1)  # [B, capacity, 1]
            router_gate_stats.append(
                (recursion_idx, g_sel.detach().float().mean().item(), g_sel.detach().float().var(unbiased=False).item())
            )

            # 5) 过共享递归块组；OESM 复用本轮干净 routing_score，不重复计算 MCSP
            H_cur = H_sel
            for layer in recursion_layers:
                H_cur = layer(
                    fts_sel,
                    None,
                    H_cur,
                    key,
                    value,
                    query_pos=pos_sel,
                    attn_masks=attn_masks,
                    query_key_padding_mask=query_key_padding_mask,
                    key_padding_mask=key_padding_mask,
                    reference_points=ref_sel,
                    oesm_score=routing_score_sel,
                    **kwargs,
                )

            # 6) 可微 gated residual：g 大的（难/被选中的）token 采纳新表示，g 小的近似早退
            H_out = g_sel * H_cur + (1.0 - g_sel) * H_sel              # [B, capacity, C_dim]

            # 7) 写回对应原始位置；未被选中的 token 保持旧值（本轮早退，仍作 read-only KV）
            sel_orig = torch.gather(active_idx, 1, sel)                # [B, capacity]，索引到 K 维
            query = query.scatter(1, sel_orig.unsqueeze(-1).expand(-1, -1, C_dim), H_out)

            # 漏斗：下一档的候选 = 本档选中的
            active_idx = sel_orig

        if self.training:
            self.router_train_step += 1
            is_main_process = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
            if is_main_process and self.router_train_step % self.router_print_interval == 0:
                stats = " | ".join(
                    f"r{recursion_idx}: g_mean={gate_mean:.4f}, g_var={gate_var:.6f}"
                    for recursion_idx, gate_mean, gate_var in router_gate_stats
                )
                print(f"[MoR Router] step={self.router_train_step} | {stats}", flush=True)

        # ============ Block D（唯一层，不路由，全部 K 个前景 token 过一次）============
        stg_D = self.enhance_MCSP[0](query)                                # [B, K, num_classes]
        query = end_layer(
            foreground_pre_layer,
            stg_D,
            query,
            key,
            value,
            query_pos=query_pos,
            attn_masks=attn_masks,
            query_key_padding_mask=query_key_padding_mask,
            key_padding_mask=key_padding_mask,
            reference_points=reference_points,
            **kwargs,
        )

        # ============ scatter 回全图（唯一一次）：只更新前景位置，背景保持原值(read-only KV) ============
        outputs = []
        for i in range(B_):
            outputs.append(
                output[i].scatter(
                    0,
                    foreground_inds[i][:focus_token_nums[i]].unsqueeze(-1).repeat(1, C_dim),
                    query[i][:focus_token_nums[i]],
                )
            )
        output = torch.stack(outputs)
        if self.post_norm_layer is not None:
            output = self.post_norm_layer(output)
        return output
    
def _get_clones(module, N, layer_share=False):
    if layer_share:
        return nn.ModuleList([module for i in range(N)])
    else:
        return nn.ModuleList([copy.deepcopy(module) for i in range(N)])
    
class FOCUS_DETRTransformerDecoder(TransformerLayerSequence):
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        feedforward_dim: int = 1024,
        attn_dropout: float = 0.1,
        ffn_dropout: float = 0.1,
        num_layers: int = 6,
        return_intermediate: bool = True,
        num_feature_levels: int = 4,
        look_forward_twice=True,
    ):
        super(FOCUS_DETRTransformerDecoder, self).__init__(
            transformer_layers=BaseTransformerLayer(
                attn=[
                    MultiheadAttention(
                        embed_dim=embed_dim,
                        num_heads=num_heads,
                        attn_drop=attn_dropout,
                        batch_first=True,
                    ),
                    MultiScaleDeformableAttention(
                        embed_dim=embed_dim,
                        num_heads=num_heads,
                        dropout=attn_dropout,
                        batch_first=True,
                        num_levels=num_feature_levels,
                    ),
                ],
                ffn=FFN(
                    embed_dim=embed_dim,
                    feedforward_dim=feedforward_dim,
                    output_dim=embed_dim,
                    ffn_drop=ffn_dropout,
                ),
                norm=nn.LayerNorm(embed_dim),
                operation_order=("self_attn", "norm", "cross_attn", "norm", "ffn", "norm"),
            ),
            num_layers=num_layers,
        )
        self.return_intermediate = return_intermediate
        self.ref_point_head = MLP(2 * embed_dim, embed_dim, embed_dim, 2)
        self.bbox_embed = None
        self.class_embed = None
        self.look_forward_twice = look_forward_twice
        self.norm = nn.LayerNorm(embed_dim)
    def forward(
        self,
        query,
        key,
        value,
        reference_points=None,  # num_queries, 4. normalized.
        query_pos=None,
        key_pos=None,
        attn_masks=None,
        query_key_padding_mask=None,
        key_padding_mask=None,
        valid_ratios=None,
        **kwargs,
    ):
        output = query
        bs, num_queries, _ = output.size()
        if reference_points.dim() == 2:
            reference_points = reference_points.unsqueeze(0).repeat(bs, 1, 1)  # bs, num_queries, 4
        intermediate = []
        intermediate_reference_points = []
        for layer_idx, layer in enumerate(self.layers):
            if reference_points.shape[-1] == 4:
                reference_points_input = (
                    reference_points[:, :, None]
                    * torch.cat([valid_ratios, valid_ratios], -1)[:, None]
                )
            else:
                assert reference_points.shape[-1] == 2
                reference_points_input = reference_points[:, :, None] * valid_ratios[:, None]
            query_sine_embed = get_sine_pos_embed(reference_points_input[:, :, 0, :])
            query_pos = self.ref_point_head(query_sine_embed)

            output = layer(
                output,
                key,
                value,
                query_pos=query_pos,
                key_pos=key_pos,
                query_sine_embed=query_sine_embed,
                attn_masks=attn_masks,
                query_key_padding_mask=query_key_padding_mask,
                key_padding_mask=key_padding_mask,
                reference_points=reference_points_input,
                **kwargs,
            )

            if self.bbox_embed is not None:
                tmp = self.bbox_embed[layer_idx](output)
                if reference_points.shape[-1] == 4:
                    new_reference_points = tmp + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                else:
                    assert reference_points.shape[-1] == 2
                    new_reference_points = tmp
                    new_reference_points[..., :2] = tmp[..., :2] + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()

            if self.return_intermediate:
                intermediate.append(self.norm(output))
                if self.look_forward_twice:
                    intermediate_reference_points.append(new_reference_points)
                else:
                    intermediate_reference_points.append(reference_points)
        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(intermediate_reference_points)
        return output, reference_points
    
class FOCUS_DETRTransformer(nn.Module):
    """Transformer module for FOCUS_DETR

    Args:
        encoder (nn.Module): encoder module.
        decoder (nn.Module): decoder module.
        as_two_stage (bool): whether to use two-stage transformer. Default False.
        num_feature_levels (int): number of feature levels. Default 4.
        two_stage_num_proposals (int): number of proposals in two-stage transformer. Default 900.
    """

    def __init__(
        self,
        encoder=None,
        decoder=None,
        num_feature_levels=4,
        two_stage_num_proposals=900,
        learnt_init_query=True,
    ):
        super(FOCUS_DETRTransformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.focus_rho = 0.5
        self.alpha = nn.Parameter(data=torch.Tensor(3), requires_grad=True)
        self.alpha.data.uniform_(-0.3, 0.3)
        self.num_feature_levels = num_feature_levels
        self.two_stage_num_proposals = two_stage_num_proposals
        self.embed_dim = self.encoder.embed_dim
        self.level_embeds = nn.Parameter(torch.Tensor(self.num_feature_levels, self.embed_dim))
        self.learnt_init_query = learnt_init_query
        if self.learnt_init_query:
            self.tgt_embed = nn.Embedding(self.two_stage_num_proposals, self.embed_dim)
        self.enc_output = nn.Linear(self.embed_dim, self.embed_dim)
        self.enc_output_norm = nn.LayerNorm(self.embed_dim)
        self.enc_mask_predictor = MaskPredictor(self.embed_dim, self.embed_dim)
        self.init_weights()

    def init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MultiScaleDeformableAttention):
                m.init_weights()
        nn.init.normal_(self.level_embeds)

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        """Get the reference points used in decoder.

        Args:
            spatial_shapes (Tensor): The shape of all
                feature maps, has shape (num_level, 2).
            valid_ratios (Tensor): The ratios of valid
                points on the feature map, has shape
                (bs, num_levels, 2)
            device (obj:`device`): The device where
                reference_points should be.

        Returns:
            Tensor: reference points used in decoder, has \
                shape (bs, num_keys, num_levels, 2).
        """
        reference_points_list = []
        for lvl, (H, W) in enumerate(spatial_shapes):
            #  TODO  check this 0.5
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H - 0.5, H, dtype=torch.float32, device=device),
                torch.linspace(0.5, W - 0.5, W, dtype=torch.float32, device=device),
            )
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points

    def get_valid_ratio(self, mask):
        """Get the valid ratios of feature maps of all levels."""
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio
    def gen_encoder_output_proposals(self, memory, memory_padding_mask, spatial_shapes, process_output=True):
        """Make region proposals for each multi-scale features considering their shapes and padding masks,
        and project & normalize the encoder outputs corresponding to these proposals.
            - center points: relative grid coordinates in the range of [0.01, 0.99] (additional mask)
            - width/height:  2^(layer_id) * s (s=0.05) / see the appendix A.4

        Tensor shape example:
            Args:
                memory: torch.Size([2, 15060, 256])
                memory_padding_mask: torch.Size([2, 15060])
                spatial_shape: torch.Size([4, 2])
            Returns:
                output_memory: torch.Size([2, 15060, 256])
                    - same shape with memory ( + additional mask + linear layer + layer norm )
                output_proposals: torch.Size([2, 15060, 4])
                    - x, y, w, h
        """
        N_, S_, C_ = memory.shape
        proposals = []
        _cur = 0
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            # level of encoded feature scale
            mask_flatten_ = memory_padding_mask[:, _cur:(_cur + H_ * W_)].view(N_, H_, W_, 1)
            valid_H = torch.sum(~mask_flatten_[:, :, 0, 0], 1)
            valid_W = torch.sum(~mask_flatten_[:, 0, :, 0], 1)

            grid_y, grid_x = torch.meshgrid(torch.linspace(0, H_ - 1, H_, dtype=torch.float32, device=memory.device),
                                            torch.linspace(0, W_ - 1, W_, dtype=torch.float32, device=memory.device))
            grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)
            scale = torch.cat([valid_W.unsqueeze(-1), valid_H.unsqueeze(-1)], 1).view(N_, 1, 1, 2)
            grid = (grid.unsqueeze(0).expand(N_, -1, -1, -1) + 0.5) / scale
            wh = torch.ones_like(grid) * 0.05 * (2.0 ** lvl)
            proposal = torch.cat((grid, wh), -1).view(N_, -1, 4)
            proposals.append(proposal)
            _cur += (H_ * W_)
        output_proposals = torch.cat(proposals, 1)
        output_proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(-1, keepdim=True)
        output_proposals = torch.log(output_proposals / (1 - output_proposals))  # inverse of sigmoid
        output_proposals = output_proposals.masked_fill(memory_padding_mask.unsqueeze(-1), float('inf'))
        output_proposals = output_proposals.masked_fill(~output_proposals_valid, float('inf'))  # sigmoid(inf) = 1

        output_memory = memory
        if process_output:
            output_memory = output_memory.masked_fill(memory_padding_mask.unsqueeze(-1), float(0))
            output_memory = output_memory.masked_fill(~output_proposals_valid, float(0))
            output_memory = self.enc_output_norm(self.enc_output(output_memory))
        return output_memory, output_proposals, (~memory_padding_mask).sum(axis=-1)

    def upsamplelike(self, inputs):
        src, size = inputs
        return F.interpolate(src, size, mode='bilinear', align_corners=True)
    def forward(
        self,
        multi_level_feats,
        multi_level_masks,
        multi_level_pos_embeds,
        query_embed,
        attn_masks,
        **kwargs,
    ):
        feat_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (feat, mask, pos_embed) in enumerate(
            zip(multi_level_feats, multi_level_masks, multi_level_pos_embeds)
        ):
            bs, c, h, w = feat.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)

            feat = feat.flatten(2).transpose(1, 2)  # bs, hw, c
            mask = mask.flatten(1)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)  # bs, hw, c
            lvl_pos_embed = pos_embed + self.level_embeds[lvl].view(1, 1, -1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            feat_flatten.append(feat)
            mask_flatten.append(mask)

        # ChannelMapper 过来的四层特征展平 + flatten，得到[B, N, 256]
        feat_flatten = torch.cat(feat_flatten, 1)   # [B, N, 256]
        mask_flatten = torch.cat(mask_flatten, 1)   # [B, N]
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1) # [B, N, 256]

        # 记录每一层空间形状
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=feat_flatten.device
        )
        # 记录每一层空间形状起始位置
        level_start_index = torch.cat(
            (spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1])
        )
        # 计算有效区域比例，防止参考点落入padding区域
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in multi_level_masks], 1)
        # 生成 Encoder reference points，deformabeattn 注意力采样参考点
        reference_points = self.get_reference_points(
            spatial_shapes, valid_ratios, device=feat.device
        )

        # Foreground Token Selector部分
        if self.focus_rho:
            backbone_output_memory, backbone_output_proposals, valid_token_nums = self.gen_encoder_output_proposals(
                feat_flatten + lvl_pos_embed_flatten, mask_flatten, spatial_shapes,
                process_output=bool(self.focus_rho))
            self.valid_token_nums = valid_token_nums
            # 关注的token数量
            focus_token_nums = (valid_token_nums * self.focus_rho).int() + 1

            foreground_topk = int(max(focus_token_nums)) #统一Batch维度的Top-k数量
            self.focus_token_nums = focus_token_nums
            foreground_score = []
            # Top-down Score Modulation 
            for i in range(self.num_feature_levels):
                if i==0:
                    backbone_lvl = backbone_output_memory[:, level_start_index[self.num_feature_levels-1]:, :]
                    score_prediction_lvl = self.enc_mask_predictor(backbone_lvl).reshape(bs,1,spatial_shapes[self.num_feature_levels-1][0],spatial_shapes[self.num_feature_levels-1][1])
                    foreground_score.append(score_prediction_lvl.view(bs, -1,1))
                else:
                    backbone_lvl = backbone_output_memory[:, level_start_index[self.num_feature_levels-i-1]:level_start_index[self.num_feature_levels-i-0], :]
                    up_score = self.upsamplelike((score_prediction_lvl, (spatial_shapes[self.num_feature_levels-i-1][0],spatial_shapes[self.num_feature_levels-i-1][1])))
                    re_backbone_lvl = backbone_lvl.reshape(bs,spatial_shapes[self.num_feature_levels-i-1][0],spatial_shapes[self.num_feature_levels-i-1][1],-1).permute(0,3,1,2)
                    backbone_lvl = backbone_lvl + (re_backbone_lvl*up_score* self.alpha[i-1]).permute(0,2,3,1).reshape(bs,-1,self.embed_dim)
                    score_prediction_lvl = self.enc_mask_predictor(backbone_lvl).reshape(bs,1,spatial_shapes[self.num_feature_levels-i-1][0],spatial_shapes[self.num_feature_levels-i-1][1])
                    foreground_score.append(score_prediction_lvl)

            #这个地方相当于是4个尺度的sorce拉直了 (flatten)
            backbone_mask_prediction = torch.cat([foreground_score[3-i].view(bs, -1,1) for i in range(len(foreground_score))], dim=1)

            temp_backbone_mask_prediction = backbone_mask_prediction
            backbone_mask_prediction = backbone_mask_prediction.squeeze(-1)
            backbone_mask_prediction = backbone_mask_prediction.masked_fill(mask_flatten,
                                                                            backbone_mask_prediction.min())
            # ForegroundTokenChoice：单次 Top-K，选取分数最高的 focus_rho(=0.5) 比例 token 位置
            # foreground_inds: [B, foreground_topk]，记录高分前景 token 在 flatten 序列中的位置
            foreground_inds = torch.topk(backbone_mask_prediction, foreground_topk, dim=1)[1]

        # two stage
        enc_topk_proposals = enc_refpoint_embed = None
        # memory是encoder的完整输出 [B, total_N, 256]
        memory = self.encoder(
            backbone_mask_prediction=backbone_mask_prediction, # token的前景分数
            focus_token_nums=focus_token_nums,   # 回填的token
            foreground_inds=foreground_inds,     # 注意这里要衔接新版
            reference_points=reference_points,   # [B, N, 4, 2]
            query=feat_flatten, # 完整多尺度特征，也是 encoder 初始状态
            key=None,
            value=feat_flatten,
            query_pos=lvl_pos_embed_flatten, # 位置编码和 level encoding
            query_key_padding_mask=mask_flatten, # [B, N] 多尺度特征的padding mask
            spatial_shapes=spatial_shapes,       # [4, 2] 四层特征图的高，宽
            level_start_index=level_start_index, # [4] 每层特征在 flatten 序列中的起点
            valid_ratios=valid_ratios,
            **kwargs,
        )
        # 完整的encoder输出，Output_memory: [B, total_N, 256]
        output_memory, output_proposals,_ = self.gen_encoder_output_proposals(
            memory, mask_flatten, spatial_shapes
        )
        # output_memory: bs, num_tokens, c
        # output_proposals: bs, num_tokens, 4. unsigmoided.
        enc_outputs_class = self.decoder.class_embed[self.decoder.num_layers](output_memory)
        enc_outputs_coord_unact = (
            self.decoder.bbox_embed[self.decoder.num_layers](output_memory) + output_proposals
        )  
        topk = self.two_stage_num_proposals
        topk_proposals = torch.topk(enc_outputs_class.max(-1)[0], topk, dim=1)[1]
        # extract region proposal boxes
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, 4)
        )  
        # unsigmoided.
        reference_points = topk_coords_unact.detach().sigmoid()
        if query_embed[1] is not None:
            reference_points = torch.cat([query_embed[1].sigmoid(), reference_points], 1)
        init_reference_out = reference_points
        # extract region features
        target_unact = torch.gather(
            output_memory, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, output_memory.shape[-1])
        )
        if self.learnt_init_query:
            target = self.tgt_embed.weight[None].repeat(bs, 1, 1)
        else:
            target = target_unact.detach()
        if query_embed[0] is not None:
            target = torch.cat([query_embed[0], target], 1)

        # decoder
        inter_states, inter_references = self.decoder(
            query=target,  # bs, num_queries, embed_dims
            key=memory,  # bs, num_tokens, embed_dims
            value=memory,  # bs, num_tokens, embed_dims
            reference_points=reference_points,  # num_queries, 4
            query_pos=None,
            key_padding_mask=mask_flatten,  # bs, num_tokens
            
            spatial_shapes=spatial_shapes,  # nlvl, 2
            level_start_index=level_start_index,  # nlvl
            valid_ratios=valid_ratios,  # bs, nlvl, 2
            attn_masks=attn_masks,
            **kwargs,
        )

        inter_references_out = inter_references
        return (
            inter_states,
            init_reference_out,
            inter_references_out,
            target_unact,
            topk_coords_unact.sigmoid(),
            temp_backbone_mask_prediction,

            # VLM分支用到
            output_memory,
            spatial_shapes,
            level_start_index,
            mask_flatten,
        )
    
class MaskPredictor(nn.Module):
    def __init__(self, in_dim, h_dim):
        super().__init__()
        self.h_dim = h_dim
        self.layer1 = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, h_dim),
            nn.GELU()
        )
        self.layer2 = nn.Sequential(
            nn.Linear(h_dim, h_dim // 2),
            nn.GELU(),
            nn.Linear(h_dim // 2, h_dim // 4),
            nn.GELU(),
            nn.Linear(h_dim // 4, 1)
        )

    def forward(self, x):
        z = self.layer1(x)
        z_local, z_global = torch.split(z, self.h_dim // 2, dim=-1)
        z_global = z_global.mean(dim=1, keepdim=True).expand(-1, z_local.shape[1], -1)
        z = torch.cat([z_local, z_global], dim=-1)
        out = self.layer2(z)
        return out
