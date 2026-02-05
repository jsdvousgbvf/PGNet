### 第一阶段bbox与GT均使用'BboxOverlaps2D'，但gt框是旋转框，因此有可能是外接矩形，格式必定为x1y1x2y2且2>1
### 第二阶段bbox使用xywhθs,最后一维应该是分类置信度，其实也还可以加权利用起来，gt框就直接是xywhθ了,我再研究研究我的东西吧，之前的代码是针对xywhθ来的且只使用了xywh
### 因为二阶段跟与预想的一样，因此可以尝试一阶段正常的，二阶段我的看看有没有提升，再考虑把两个都写上，先通过维度判断阶段再进行不同方法加权，因为计算方法不一样对吧
### 最牛逼的就是分xy方向用双核高斯加权中心度

# Copyright (c) OpenMMLab. All rights reserved.
import torch

from ..iou_calculators import build_iou_calculator
from mmdet.core.bbox import AssignResult
from mmdet.core.bbox import BaseAssigner
from ..builder import ROTATED_BBOX_ASSIGNERS


@ROTATED_BBOX_ASSIGNERS.register_module()
class GGCA(BaseAssigner):
    def __init__(self,
                 pos_iou_thr,
                 neg_iou_thr,
                 min_pos_iou=.0,
                 gt_max_assign_all=True,
                 ignore_iof_thr=-1,
                 ignore_wrt_candidates=True,
                 match_low_quality=True,
                 gpu_assign_thr=-1,
                 iou_calculator=dict(type='BboxOverlaps2D')):
        self.pos_iou_thr = pos_iou_thr
        self.neg_iou_thr = neg_iou_thr
        self.min_pos_iou = min_pos_iou
        self.gt_max_assign_all = gt_max_assign_all
        self.ignore_iof_thr = ignore_iof_thr
        self.ignore_wrt_candidates = ignore_wrt_candidates
        self.gpu_assign_thr = gpu_assign_thr
        self.match_low_quality = match_low_quality
        self.iou_calculator = build_iou_calculator(iou_calculator)

    def assign(self, bboxes, gt_bboxes, gt_bboxes_ignore=None, gt_labels=None):
        assign_on_cpu = True if (self.gpu_assign_thr > 0) and (
                gt_bboxes.shape[0] > self.gpu_assign_thr) else False

        if assign_on_cpu:
            device = bboxes.device
            bboxes = bboxes.cpu()
            gt_bboxes = gt_bboxes.cpu()
            if gt_bboxes_ignore is not None:
                gt_bboxes_ignore = gt_bboxes_ignore.cpu()
            if gt_labels is not None:
                gt_labels = gt_labels.cpu()

        overlaps = self.combined_score(gt_bboxes, bboxes, alpha=0.8, sigma_ratio=1.5)

        if (self.ignore_iof_thr > 0 and gt_bboxes_ignore is not None
                and gt_bboxes_ignore.numel() > 0 and bboxes.numel() > 0):
            if self.ignore_wrt_candidates:
                ignore_overlaps = self.iou_calculator(
                    bboxes, gt_bboxes_ignore, mode='iof')
                ignore_max_overlaps, _ = ignore_overlaps.max(dim=1)
            else:
                ignore_overlaps = self.iou_calculator(
                    gt_bboxes_ignore, bboxes, mode='iof')
                ignore_max_overlaps, _ = ignore_overlaps.max(dim=0)
            overlaps[:, ignore_max_overlaps > self.ignore_iof_thr] = -1

        assign_result = self.assign_wrt_overlaps(overlaps, gt_labels)

        if assign_on_cpu:
            assign_result.gt_inds = assign_result.gt_inds.to(device)
            assign_result.max_overlaps = assign_result.max_overlaps.to(device)
            if assign_result.labels is not None:
                assign_result.labels = assign_result.labels.to(device)
        return assign_result

    def assign_wrt_overlaps(self, overlaps, gt_labels=None):
        num_gts, num_bboxes = overlaps.size(0), overlaps.size(1)
        assigned_gt_inds = overlaps.new_full((num_bboxes,),
                                             -1,
                                             dtype=torch.long)
        if num_gts == 0 or num_bboxes == 0:
            max_overlaps = overlaps.new_zeros((num_bboxes,))
            if num_gts == 0:
                assigned_gt_inds[:] = 0
            if gt_labels is None:
                assigned_labels = None
            else:
                assigned_labels = overlaps.new_full((num_bboxes,),
                                                    -1,
                                                    dtype=torch.long)
            return AssignResult(
                num_gts,
                assigned_gt_inds,
                max_overlaps,
                labels=assigned_labels)
        max_overlaps, argmax_overlaps = overlaps.max(dim=0)
        gt_max_overlaps, gt_argmax_overlaps = overlaps.max(dim=1)
        if isinstance(self.neg_iou_thr, float):
            assigned_gt_inds[(max_overlaps >= 0)
                             & (max_overlaps < self.neg_iou_thr)] = 0
        elif isinstance(self.neg_iou_thr, tuple):
            assert len(self.neg_iou_thr) == 2
            assigned_gt_inds[(max_overlaps >= self.neg_iou_thr[0])
                             & (max_overlaps < self.neg_iou_thr[1])] = 0
        pos_inds = max_overlaps >= self.pos_iou_thr
        assigned_gt_inds[pos_inds] = argmax_overlaps[pos_inds] + 1
        if self.match_low_quality:
            for i in range(num_gts):
                if gt_max_overlaps[i] >= self.min_pos_iou:
                    if self.gt_max_assign_all:
                        max_iou_inds = overlaps[i, :] == gt_max_overlaps[i]
                        assigned_gt_inds[max_iou_inds] = i + 1
                    else:
                        assigned_gt_inds[gt_argmax_overlaps[i]] = i + 1
        if gt_labels is not None:
            assigned_labels = assigned_gt_inds.new_full((num_bboxes,), -1)
            pos_inds = torch.nonzero(
                assigned_gt_inds > 0, as_tuple=False).squeeze()
            if pos_inds.numel() > 0:
                assigned_labels[pos_inds] = gt_labels[
                    assigned_gt_inds[pos_inds] - 1]
        else:
            assigned_labels = None

        return AssignResult(
            num_gts, assigned_gt_inds, max_overlaps, labels=assigned_labels)

    def gaussian_center_score_xyxy(self, gt_bboxes, bboxes, sigma_ratio=3.0):
        gt_xy = (gt_bboxes[:, :2] + gt_bboxes[:, 2:]) / 2  # (k, 2)
        gt_wh = (gt_bboxes[:, 2:] - gt_bboxes[:, :2]).clamp(min=1e-6)  # (k, 2)
        gt_diag = torch.norm(gt_wh, dim=1)  # (k,)
        radius = gt_diag / 2  # (k,)
        bbox_xy = (bboxes[:, :2] + bboxes[:, 2:]) / 2  # (n, 2)
        diff = gt_xy[:, None, :] - bbox_xy[None, :, :]  # (k, n, 2)
        dists = torch.norm(diff, dim=2)  # (k, n)
        sigma = (radius / sigma_ratio).unsqueeze(1)  # (k, 1)
        scores = torch.exp(- (dists / sigma) ** 2)  # (k, n)
        scores[dists >= radius.unsqueeze(1)] = 0
        return scores

    def gaussian_center_distance_scores(self, gt_bboxes, bboxes, sigma_ratio=3.0, clamp=True):
        gt_xy = gt_bboxes[:, :2]  # (k, 2)
        gt_wh = gt_bboxes[:, 2:4]  # (k, 2)
        gt_diag = torch.norm(gt_wh, dim=1)  # (k,)
        radius = gt_diag / 2  # (k,)
        bbox_xy = bboxes[:, :2]  # (n, 2)
        diff = gt_xy[:, None, :] - bbox_xy[None, :, :]  # (k, n, 2)
        dists = torch.norm(diff, dim=2)  # (k, n)
        sigma = (radius / sigma_ratio).unsqueeze(1)  # (k, 1)
        scores = torch.exp(- (dists / sigma) ** 2)  # (k, n)
        if clamp:
            scores[dists >= radius.unsqueeze(1)] = 0
        return scores

    def combined_score(self, gt_bboxes, bboxes, alpha=0.0, sigma_ratio=0.0):
        gt_dim = gt_bboxes.size(1)
        bbox_dim = bboxes.size(1)
        overlaps = self.iou_calculator(gt_bboxes, bboxes)  # (k, n)
        if gt_dim == 4:
            scores = self.gaussian_center_score_xyxy(gt_bboxes, bboxes, sigma_ratio)
        else:
            scores = self.gaussian_center_distance_scores(gt_bboxes, bboxes, sigma_ratio)

        return alpha * overlaps + (1 - alpha) * scores



