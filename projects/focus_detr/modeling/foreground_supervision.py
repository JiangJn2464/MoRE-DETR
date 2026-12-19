import math, random
import copy
from typing import Optional
from detrex.utils import inverse_sigmoid
from detrex.layers.box_ops import box_cxcywh_to_xyxy

import torch
from typing import List
import torch.nn.functional as F

from torch import nn, Tensor


DEFAULT_GT_AREA_RANGES = (
    (0, 1024),
    (256, 2304),
    (1024, 9216),
    (4096, float("inf")),
)


def coords_fmap2orig(feature, stride):
    '''
    transfor one fmap coords to orig coords
    Args
    featurn [batch_size,h,w,c]
    stride int
    Returns
    coords [n,2]
    '''
    h, w = feature.shape[1:3]
    # print(h)
    # print(w)
    shifts_x = torch.arange(0, w * stride, stride, dtype=torch.float32)
    shifts_y = torch.arange(0, h * stride, stride, dtype=torch.float32)
    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x)
    # print(shift_y.shape)
    # print(shift_x.shape)
    shift_x = torch.reshape(shift_x, [-1])
    shift_y = torch.reshape(shift_y, [-1])
    coords = torch.stack([shift_x, shift_y], -1) + stride // 2
    return coords


def build_token_boxes(feature, stride):
    """将当前特征层的每个空间位置还原为输入图像上的网格框。"""
    h, w = feature.shape[-2:]
    shifts_y, shifts_x = torch.meshgrid(
        torch.arange(h, device=feature.device, dtype=torch.float32),
        torch.arange(w, device=feature.device, dtype=torch.float32),
        indexing="ij",
    )
    x1 = shifts_x.reshape(-1) * stride
    y1 = shifts_y.reshape(-1) * stride
    x2 = x1 + stride
    y2 = y1 + stride
    return torch.stack([x1, y1, x2, y2], dim=-1)


def match_token_boxes_to_gt(
    token_boxes, gt_boxes, overlap_threshold, gt_chunk_size
):
    """分块判断 token 与 GT 的 IoM 是否超过阈值，返回 [H*W] 布尔 mask。"""
    token_num = token_boxes.shape[0]
    positive_mask = torch.zeros(
        token_num, dtype=torch.bool, device=token_boxes.device
    )

    # 后续 GT 块只检查尚未被标为正样本的 token。
    remaining_indices = torch.arange(token_num, device=token_boxes.device)
    token_wh = (token_boxes[:, 2:] - token_boxes[:, :2]).clamp(min=0)
    token_area = token_wh[:, 0] * token_wh[:, 1]  # [H*W]

    # 分块可以避免一次构造巨大的 [H*W, M] 中间张量。
    for gt_chunk in gt_boxes.split(gt_chunk_size, dim=0):
        if remaining_indices.numel() == 0:
            break

        remaining_boxes = token_boxes[remaining_indices]  # [R, 4]
        remaining_area = token_area[remaining_indices]  # [R]

        # 分别计算交集宽和高，中间张量形状均为 [R, G]。
        intersection_w = (
            torch.minimum(remaining_boxes[:, None, 2], gt_chunk[None, :, 2])
            - torch.maximum(remaining_boxes[:, None, 0], gt_chunk[None, :, 0])
        ).clamp(min=0)
        intersection_h = (
            torch.minimum(remaining_boxes[:, None, 3], gt_chunk[None, :, 3])
            - torch.maximum(remaining_boxes[:, None, 1], gt_chunk[None, :, 1])
        ).clamp(min=0)
        intersection_area = intersection_w * intersection_h

        gt_wh = (gt_chunk[:, 2:] - gt_chunk[:, :2]).clamp(min=0)
        gt_area = gt_wh[:, 0] * gt_wh[:, 1]  # [G]
        minimum_area = torch.minimum(remaining_area[:, None], gt_area[None, :])

        # IoM > threshold 等价于 intersection > threshold * minimum_area，
        # 因此不需要执行除法，也不需要保存完整的 IoM 浮点张量。
        matched_in_chunk = intersection_area > overlap_threshold * minimum_area
        newly_positive = matched_in_chunk.any(dim=1)  # [R]

        # 已经为正的 token 从 remaining_indices 中移除，后续不再重复计算。
        positive_mask[remaining_indices[newly_positive]] = True
        remaining_indices = remaining_indices[~newly_positive]

    return positive_mask


class GenTargets(nn.Module):
    def __init__(
        self, strides, limit_range, overlap_threshold=0.24, gt_chunk_size=32
    ):
        super().__init__()
        self.strides = strides
        self.limit_range = limit_range
        self.overlap_threshold = overlap_threshold
        self.gt_chunk_size = gt_chunk_size
        assert len(strides) == len(limit_range)
        assert gt_chunk_size > 0

    def forward(self, srcs, gt_boxes, batch_classes):
        '''
        Args:
        srcs: four feature levels, each shaped [batch_size, 256, h, w]
        srcs = [
            P3,  # [B, 256, H3, W3]，stride=8
            P4,  # [B, 256, H4, W4]，stride=16
            P5,  # [B, 256, H5, W5]，stride=32
            P6,  # [B, 256, H6, W6]，stride=64
        ]
        gt_boxes: padded GT boxes in image-pixel xyxy format [batch_size, m, 4]
        batch_classes: foreground labels (1) or padding labels (-1) [batch_size, m]
        Returns
        cls_targets: binary token targets [batch_size, sum(h*w), 1]
        '''
        cls_logits = srcs
        gt_boxes = gt_boxes
        classes = batch_classes
        cls_targets_all_level = []
        assert len(self.strides) == len(cls_logits)
        for level in range(len(cls_logits)):
            level_out = cls_logits[level]
            level_targets = self._gen_level_targets(level_out, gt_boxes, classes, self.strides[level],
                                                    self.limit_range[level])
            cls_targets_all_level.append(level_targets)
        return torch.cat(cls_targets_all_level, dim=1)

    def _gen_level_targets(self, out, gt_boxes, classes, stride, limit_range):
        '''
        Args:
        out: one feature level [batch_size, 256, h, w]
        gt_boxes: padded GT boxes [batch_size, m, 4]
        classes: foreground or padding labels [batch_size, m]
        stride: the current feature level stride
        limit_range: the current feature level GT-area range
        Returns:
        cls_targets: current-level token targets [batch_size, h*w, 1]
        '''
        batch_size = out.shape[0]
        h, w = out.shape[-2:]
        token_num = h * w

        # 当前层每个 token 对应一个 stride x stride 的图像区域。
        token_boxes = build_token_boxes(out, stride).to(
            device=gt_boxes.device, dtype=gt_boxes.dtype
        )  # [H*W, 4]

        # 直接使用 GT 框面积进行四尺度分层。
        gt_width = (gt_boxes[..., 2] - gt_boxes[..., 0]).clamp(min=0)
        gt_height = (gt_boxes[..., 3] - gt_boxes[..., 1]).clamp(min=0)
        gt_area = gt_width * gt_height  # [B, M]

        # 当前 GT 只有落入本层尺度区间时，才能监督这一层的 token。
        lower_bound, upper_bound = limit_range
        mask_in_level = (gt_area >= lower_bound) & (gt_area < upper_bound)  # [B, M]

        # classes=-1 表示为了对齐 batch 而补出的无效 GT，不能参与正样本匹配。
        mask_valid_gt = classes > 0  # [B, M]

        # 先过滤 GT，再逐张图片分块匹配，避免计算 padding 和其他 level 的 GT。
        mask_valid_level_gt = mask_in_level & mask_valid_gt  # [B, M]
        cls_targets = torch.zeros(
            (batch_size, token_num, 1),
            dtype=gt_boxes.dtype,
            device=gt_boxes.device,
        )
        for batch_index in range(batch_size):
            level_gt_boxes = gt_boxes[batch_index, mask_valid_level_gt[batch_index]]
            positive_mask = match_token_boxes_to_gt(
                token_boxes,
                level_gt_boxes,
                self.overlap_threshold,
                self.gt_chunk_size,
            )
            cls_targets[batch_index, :, 0] = positive_mask.to(gt_boxes.dtype)

        assert cls_targets.shape == (batch_size, token_num, 1)
        return cls_targets


def focal_loss_from_logits(preds, targets, gamma=2.0, alpha=0.25):
    '''
    Args:
    preds: [n,class_num]
    targets: [n,class_num]
    '''
    preds = preds.float()
    targets = targets.float()
    prob = preds.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(
        preds, targets, reduction="none"
    )
    pt = prob * targets + (1.0 - prob) * (1.0 - targets)
    weight = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = weight * torch.pow((1.0 - pt), gamma) * ce_loss
    return loss.sum()


def compute_cls_loss(preds, targets, mask):
    '''
    Args
    preds: list contains five level pred [batch_size,class_num,_h,_w]
    targets: [batch_size,sum(_h*_w),1]
    mask: [batch_size,sum(_h*_w)]
    '''
    batch_size = targets.shape[0]
    class_num = preds[0].shape[1]
    mask = mask.unsqueeze(dim=-1)
    # mask=targets>-1#[batch_size,sum(_h*_w),1]
    num_pos = torch.sum(mask, dim=[1, 2]).clamp_(min=1).float()  # [batch_size,]

    assert preds.shape[:2] == targets.shape[:2]
    loss = []
    for batch_index in range(batch_size):
        pred_pos = preds[batch_index]  # [sum(_h*_w),class_num]
        target_pos = targets[batch_index]  # [sum(_h*_w),1]
        target_pos = (torch.arange(1, class_num + 1, device=target_pos.device)[None,
                      :] == target_pos).float()  # sparse-->onehot
        loss.append(focal_loss_from_logits(pred_pos, target_pos).view(1))
    return torch.cat(loss, dim=0) / num_pos  # [batch_size,]
