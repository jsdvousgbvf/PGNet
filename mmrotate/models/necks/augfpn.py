import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, xavier_init
from mmrotate.models.builder import ROTATED_NECKS
from typing import List, Union
from mmcv.runner import BaseModule  # 支持 init_cfg

@ROTATED_NECKS.register_module()
class HighFPN(BaseModule):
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
        init_cfg=dict(type='Xavier', layer='Conv2d', distribution='uniform'),
        pool_ratios=[0.1, 0.2, 0.3]
    ):
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.no_norm_on_lateral = no_norm_on_lateral
        self.pool_ratios = pool_ratios

        if end_level == -1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= self.num_ins - start_level
        else:
            self.backbone_end_level = end_level
            assert end_level <= len(in_channels)
            assert num_outs == end_level - start_level

        self.start_level = start_level
        self.end_level = end_level
        self.add_extra_convs = add_extra_convs

        # lateral and FPN convs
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
                inplace=False
            )
            fpn_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False
            )
            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

        # adaptive pooling lateral convs
        self.high_lateral_conv = nn.ModuleList(
            [nn.Conv2d(in_channels[-1], out_channels, 1) for _ in range(len(self.pool_ratios))]
        )
        self.high_lateral_conv_attention = nn.Sequential(
            nn.Conv2d(out_channels * len(self.pool_ratios), out_channels, 1),
            nn.ReLU(),
            nn.Conv2d(out_channels, len(self.pool_ratios), 3, padding=1)
        )

        # extra conv layers
        extra_levels = num_outs - self.backbone_end_level + self.start_level
        if self.add_extra_convs and extra_levels >= 1:
            for i in range(extra_levels):
                in_ch = self.in_channels[self.backbone_end_level - 1] if i == 0 and self.add_extra_convs == 'on_input' else out_channels
                extra_fpn_conv = ConvModule(
                    in_ch,
                    out_channels,
                    3,
                    stride=2,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                    inplace=False
                )
                self.fpn_convs.append(extra_fpn_conv)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                xavier_init(m, distribution='uniform')
        for m in self.high_lateral_conv_attention.modules():
            if isinstance(m, nn.Conv2d):
                xavier_init(m, distribution='uniform')

    def forward(self, inputs):
        assert len(inputs) == len(self.in_channels)

        # lateral features
        laterals = [self.lateral_convs[i](inputs[i + self.start_level])
                    for i in range(len(self.lateral_convs))]

        # adaptive pooling features
        h, w = inputs[-1].size(2), inputs[-1].size(3)
        adap_pool_features = [
            F.interpolate(
                self.high_lateral_conv[j](
                    F.adaptive_avg_pool2d(
                        inputs[-1],
                        output_size=(max(1, int(h * self.pool_ratios[j])),
                                     max(1, int(w * self.pool_ratios[j])))
                    )
                ),
                size=(h, w),
                mode='bilinear',
                align_corners=True
            ) for j in range(len(self.pool_ratios))
        ]

        concat_features = torch.cat(adap_pool_features, dim=1)
        fusion_weights = torch.sigmoid(self.high_lateral_conv_attention(concat_features))
        adap_pool_fusion = sum(
            fusion_weights[:, i:i+1, :, :] * adap_pool_features[i] for i in range(len(self.pool_ratios))
        )

        raw_laterals = [l.clone() for l in laterals]

        # top-down fusion
        laterals[-1] += adap_pool_fusion
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] += F.interpolate(laterals[i], scale_factor=2, mode='nearest')

        # output convs
        outs = [self.fpn_convs[i](laterals[i]) for i in range(len(laterals))]

        # extra layers
        if self.num_outs > len(outs):
            if not self.add_extra_convs:
                for _ in range(self.num_outs - len(outs)):
                    outs.append(F.max_pool2d(outs[-1], 1, stride=2))
            else:
                orig = inputs[self.backbone_end_level - 1]
                outs.append(self.fpn_convs[len(laterals)](orig))
                for i in range(len(laterals) + 1, self.num_outs):
                    outs.append(self.fpn_convs[i](outs[-1]))

        return tuple(outs)