# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from timm.models.layers import DropPath
from mmcv.cnn import ConvModule
from mmcv.ops import DeformConv2d, ModulatedDeformConv2d
from mmengine.model import BaseModule
from mmrotate.models.builder import ROTATED_NECKS


class MultiDeformAlign(nn.Module):
    def __init__(self, in_channels, num_feats):
        super(MultiDeformAlign, self).__init__()
        self.num_feats = num_feats
        self.offset_mask_channels = (18 + 9) * num_feats
        self.offset_mask_conv = nn.Sequential(
            nn.Conv2d(
                in_channels * num_feats,
                self.offset_mask_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(self.offset_mask_channels),
            nn.ReLU(inplace=True)
        )
        self.dcn_list = nn.ModuleList([
            ModulatedDeformConv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                deform_groups=1
            ) for _ in range(num_feats)
        ])
        nn.init.constant_(self.offset_mask_conv[0].weight, 0)
        nn.init.constant_(self.offset_mask_conv[0].bias, 0)

    def forward(self, feat_list):
        x = torch.cat(feat_list, dim=1)
        offset_mask = self.offset_mask_conv(x)  
        offset_mask_splits = torch.chunk(offset_mask, self.num_feats, dim=1)
        out_feats = []
        for i in range(self.num_feats):
            offset = offset_mask_splits[i][:, :18, :, :]
            mask   = offset_mask_splits[i][:, 18:, :, :]
            mask   = torch.sigmoid(mask)  
            out = self.dcn_list[i](feat_list[i], offset.contiguous(), mask.contiguous())
            out_feats.append(out)
        return out_feats


class PAPF(nn.Module):
    def __init__(self, in_channels=256):
        super(PAPF, self).__init__()
        self.align_fuse012 = MultiDeformAlign(in_channels, num_feats=3)
        self.fuse012 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.align_fuse123 = MultiDeformAlign(in_channels, num_feats=3)
        self.fuse123 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.align_fuse_01 = MultiDeformAlign(in_channels, num_feats=2)
        self.fuse_01 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.align_fuse_23 = MultiDeformAlign(in_channels, num_feats=2)
        self.fuse_23 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, feats):
        P0, P1, P2, P3 = feats
        P0_down = F.max_pool2d(P0, kernel_size=2)
        P2_up = F.interpolate(P2, size=P1.shape[2:], mode='nearest')
        [P0_down_align, P1_align, P2_up_align] = self.align_fuse012([P0_down, P1, P2_up])
        F1 = self.fuse012(P0_down_align + P1_align + P2_up_align)
        P1_down = F.max_pool2d(P1, kernel_size=2)
        P3_up = F.interpolate(P3, size=P2.shape[2:], mode='nearest')
        [P1_down_align, P2_align, P3_up_align] = self.align_fuse123([P1_down, P2, P3_up])
        F2 = self.fuse123(P1_down_align + P2_align + P3_up_align)
        F1 = F1 + P1         
        F2 = F2 + P2    
        F1_up = F.interpolate(F1, size=P0.shape[2:], mode='nearest')
        [P0_align, F1_up_align] = self.align_fuse_01([P0, F1_up])
        F0 = self.fuse_01(P0_align + F1_up_align)
        F2_down = F.max_pool2d(F2, kernel_size=2)
        [P3_align, F2_down_align] = self.align_fuse_23([P3, F2_down])
        F3 = self.fuse_23(P3_align + F2_down_align)
        F0 = F0 + P0          
        F3 = F3 + P3         

        return [F0, F1, F2, F3]
      



@ROTATED_NECKS.register_module()
class PAPFFPN(BaseModule):
    def __init__(
            self,
            in_channels: List[int],
            out_channels: int,
            num_outs: int,
            start_level: int = 0,
            end_level: int = -1,
            add_extra_convs: Union[bool, str] = False,
            relu_before_extra_convs: bool = False,
            no_norm_on_lateral: bool = False,
            conv_cfg=None,
            norm_cfg=None,
            act_cfg=None,
            upsample_cfg=dict(mode='nearest'),
            init_cfg=dict(
                type='Xavier', layer='Conv2d', distribution='uniform')):
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.relu_before_extra_convs = relu_before_extra_convs
        self.no_norm_on_lateral = no_norm_on_lateral
        self.fp16_enabled = False
        self.upsample_cfg = upsample_cfg.copy()

        if end_level == -1 or end_level == self.num_ins - 1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= self.num_ins - start_level
        else:
            # if end_level is not the last level, no extra level is allowed
            self.backbone_end_level = end_level + 1
            assert end_level < self.num_ins
            assert num_outs == end_level - start_level + 1
        self.start_level = start_level
        self.end_level = end_level
        self.add_extra_convs = add_extra_convs
        assert isinstance(add_extra_convs, (str, bool))
        if isinstance(add_extra_convs, str):
            # Extra_convs_source choices: 'on_input', 'on_lateral', 'on_output'
            assert add_extra_convs in ('on_input', 'on_lateral', 'on_output')
        elif add_extra_convs:  # True
            self.add_extra_convs = 'on_input'

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()


        for i in range(self.start_level, self.backbone_end_level):
            l_conv = ConvModule(
                in_channels[i],
                out_channels,
                1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg if not self.no_norm_on_lateral else None,
                act_cfg=act_cfg,
                inplace=False)
            fpn_conv = ConvModule(
                out_channels,
                out_channels ,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)

            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

        self.PAPF = PAPF()
        
        # add extra conv layers (e.g., RetinaNet)
        extra_levels = num_outs - self.backbone_end_level + self.start_level
        if self.add_extra_convs and extra_levels >= 1:
            for i in range(extra_levels):
                if i == 0 and self.add_extra_convs == 'on_input':
                    in_channels = self.in_channels[self.backbone_end_level - 1]
                else:
                    in_channels = out_channels
                extra_fpn_conv = ConvModule(
                    in_channels,
                    out_channels,
                    3,
                    stride=2,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                    inplace=False)
                self.fpn_convs.append(extra_fpn_conv)

    def forward(self, inputs: Tuple[Tensor]) -> tuple:
        assert len(inputs) == len(self.in_channels)

        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        used_backbone_levels = len(laterals)
        laterals = self.PAPF(laterals)
        
        for i in range(used_backbone_levels - 1, 0, -1):
            if 'scale_factor' in self.upsample_cfg:
                laterals[i - 1] = laterals[i - 1] + F.interpolate(
                    laterals[i], **self.upsample_cfg)
            else:
                prev_shape = laterals[i - 1].shape[2:]
                laterals[i - 1] = laterals[i - 1] + F.interpolate(
                    laterals[i], size=prev_shape, **self.upsample_cfg)

        outs = [self.fpn_convs[i](laterals[i]) for i in range(used_backbone_levels)]


        # part 2: add extra levels
        if self.num_outs > len(outs):
            # use max pool to get more levels on top of outputs
            # (e.g., Faster R-CNN, Mask R-CNN)
            if not self.add_extra_convs:
                for i in range(self.num_outs - used_backbone_levels):
                    outs.append(F.max_pool2d(outs[-1], 1, stride=2))
            # add conv layers on top of original feature maps (RetinaNet)
            else:
                if self.add_extra_convs == 'on_input':
                    extra_source = inputs[self.backbone_end_level - 1]
                elif self.add_extra_convs == 'on_lateral':
                    extra_source = laterals[-1]
                elif self.add_extra_convs == 'on_output':
                    extra_source = outs[-1]
                else:
                    raise NotImplementedError
                outs.append(self.fpn_convs[used_backbone_levels](extra_source))
                for i in range(used_backbone_levels + 1, self.num_outs):
                    if self.relu_before_extra_convs:
                        outs.append(self.fpn_convs[i](F.relu(outs[-1])))
                    else:
                        outs.append(self.fpn_convs[i](outs[-1]))
        return tuple(outs)






