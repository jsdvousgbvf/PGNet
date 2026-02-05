import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional
from ..builder import ROTATED_LOSSES
from mmdet.models.losses.utils import weighted_loss
import torch.nn.functional as F


@weighted_loss
def smooth_l1_loss(pred: Tensor, target: Tensor, beta: float = 1.0, ar_weight: Optional[Tensor] = None) -> Tensor:
    assert beta > 0
    if target.numel() == 0:
        return pred.sum() * 0

    diff = torch.abs(pred - target)
    loss = torch.where(diff < beta, 0.5 * diff * diff / beta, diff - 0.5 * beta)

    if ar_weight is not None:
        loss[:, -1] *= ar_weight  # 仅调整角度损失

    return loss


@weighted_loss
def l1_loss(pred: Tensor, target: Tensor, ar_weight: Optional[Tensor] = None) -> Tensor:
    if target.numel() == 0:
        return pred.sum() * 0

    loss = torch.abs(pred - target)

    if ar_weight is not None:
        loss[:, -1] *= ar_weight  # 仅调整角度损失

    return loss


@ROTATED_LOSSES.register_module()
class ARSmoothL1Loss(nn.Module):
    def __init__(self, beta: float = 1.0, reduction: str = 'mean', loss_weight: float = 1.0) -> None:
        super().__init__()
        self.beta = beta
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self, pred: Tensor, target: Tensor, width: Tensor, height: Tensor,
                weight: Optional[Tensor] = None, avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None, **kwargs) -> Tensor:
        
        if weight is not None and not torch.any(weight > 0):
            if pred.dim() == weight.dim() + 1:
                weight = weight.unsqueeze(1)
            return (pred * weight).sum()

        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = reduction_override if reduction_override else self.reduction

        # **改进的宽高比加权方式**
        raw_ar = width / (height + 1e-6)  # 避免除0
        ar_weight = torch.log(raw_ar + 1)  # 使用 log(AR + 1) 缓解梯度问题
        ar_weight = torch.clamp(ar_weight, min=1, max=3)  # 约束权重范围

        loss_bbox = self.loss_weight * smooth_l1_loss(
            pred, target, beta=self.beta, ar_weight=ar_weight, reduction=reduction, avg_factor=avg_factor, **kwargs)
        return loss_bbox


@MODELS.register_module()
class L1Loss(nn.Module):
    def __init__(self, reduction: str = 'mean', loss_weight: float = 1.0) -> None:
        super().__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self, pred: Tensor, target: Tensor, width: Tensor, height: Tensor,
                weight: Optional[Tensor] = None, avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None) -> Tensor:

        if weight is not None and not torch.any(weight > 0):
            if pred.dim() == weight.dim() + 1:
                weight = weight.unsqueeze(1)
            return (pred * weight).sum()

        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = reduction_override if reduction_override else self.reduction

        # **改进的宽高比加权方式**
        raw_ar = width / (height + 1e-6)
        ar_weight = torch.log(raw_ar + 1)
        ar_weight = torch.clamp(ar_weight, min=1, max=3)  # 限制最大权重

        loss_bbox = self.loss_weight * l1_loss(pred, target, ar_weight=ar_weight, reduction=reduction, avg_factor=avg_factor)
        return loss_bbox

