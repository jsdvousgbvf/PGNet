
from torchinfo import summary
import torch
import torch.nn as nn
from torch.nn.modules.utils import _pair as to_2tuple
from mmcv.cnn.utils.weight_init import (constant_init, normal_init,
                                        trunc_normal_init)
from ..builder import ROTATED_BACKBONES
from mmcv.runner import BaseModule
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import math
from functools import partial
import warnings
from mmcv.cnn import build_norm_layer
from pytorch_wavelets import DWTForward


class Downsampling(nn.Module):
    """ Image to Patch Embedding
    """

    def __init__(self, img_size=1024, patch_size=7, stride=4, in_chans=3, embed_dim=768, norm_cfg=None):
        super().__init__()
        patch_size = to_2tuple(patch_size)# 简单来说就是生成（7，7）这样的，然后传给下面做卷积核大小
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2))
        if norm_cfg:
            self.norm = build_norm_layer(norm_cfg, embed_dim)[1]
        else:
            self.norm = nn.BatchNorm2d(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = self.norm(x)
        return x, H, W


# mlp模块，组成部分参考forward:1x1卷积、深度可分离卷积、GELU激活函数、dropout、1x1卷积、dropout
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.conv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, bias=True, groups=hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.conv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


 # Frequency-Enhanced Dual Branch Module (FEDB)
class FEDBBlock(nn.Module):
    def __init__(self, in_channels, freq_enhance_feature_size_list=None, drop_path=0.1):
        super().__init__()
        if freq_enhance_feature_size_list is None:
            freq_enhance_feature_size_list = [256, 128]

        split_channels = in_channels // 2


        self.freq_enhance_feature_size_list= freq_enhance_feature_size_list
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # 高频分支
        self.high_freq_conv3 = nn.Conv2d(split_channels, split_channels, 3, 1, 1, groups=split_channels)
        self.high_freq_conv5 = nn.Conv2d(split_channels, split_channels, 5, 1, 2, groups=split_channels)

        # 低频分支
        self.low_freq_conv7 = nn.Conv2d(split_channels, split_channels, 7, 1, 3, groups=split_channels)
        self.low_freq_conv9 = nn.Conv2d(split_channels, split_channels, 9, 1, 4, groups=split_channels)

        # 高低频内部分支1x1交互模块
        self.high_interaction = nn.Sequential(
            nn.Conv2d(split_channels, split_channels, 1, 1),
            nn.BatchNorm2d(split_channels),
            nn.GELU()
        )
        self.low_interaction = nn.Sequential(
            nn.Conv2d(split_channels, split_channels, 1, 1),
            nn.BatchNorm2d(split_channels),
            nn.GELU()
        )

    def forward(self, x, high_freq_w_list, low_freq_w_list):
        # 获取输入特征图x的通道数
        c = x.shape[1]

        # 按通道拆分成高低频分支
        high_freq, low_freq = x[:, :c // 2], x[:, c // 2:]

        # 如果x.shape[2]即特征图尺寸属于freq_enhance_list中的任何一个，进行频率增强
        if any(size == x.shape[2] for size in self.freq_enhance_feature_size_list):
            # 找到对应尺寸的权重图
            high_freq_weight = get_closest_weight(high_freq_w_list, x.shape[2])
            low_freq_weight = get_closest_weight(low_freq_w_list, x.shape[2])
            # 进行高低频增强+残差
            high_freq = high_freq + high_freq * high_freq_weight
            low_freq = low_freq + low_freq * low_freq_weight

        # 高频分支
        high_out = high_freq + self.drop_path(self.high_interaction(self.high_freq_conv3(high_freq) + self.high_freq_conv5(high_freq)))

        # 低频分支
        low_out = low_freq + self.drop_path(self.low_interaction(self.low_freq_conv7(low_freq) + self.low_freq_conv9(low_freq)))

        # 分支融合 + DropPath
        out = x + self.drop_path(torch.cat([high_out, low_out], dim=1))

        return out

class Block(nn.Module):
    def __init__(self, in_channels, freq_enhance_feature_size_list=None, drop_path=0., mlp_ratio=4., drop=0., act_layer=nn.GELU, norm_cfg=None):
        super().__init__()
        if norm_cfg:
            self.norm1 = build_norm_layer(norm_cfg, in_channels)[1]
            self.norm2 = build_norm_layer(norm_cfg, in_channels)[1]
        else:
            self.norm1 = nn.BatchNorm2d(in_channels)
            self.norm2 = nn.BatchNorm2d(in_channels)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.fedb = FEDBBlock(in_channels,freq_enhance_feature_size_list,drop_path)
        mlp_hidden_dim = int(in_channels * mlp_ratio)
        self.mlp = Mlp(in_features=in_channels, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        layer_scale_init_value = 1e-2
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init_value * torch.ones((in_channels)), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init_value * torch.ones((in_channels)), requires_grad=True)

    def forward(self, x, high_freq_w_list, low_freq_w_list):
        x = x + self.drop_path(self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) * self.fedb(self.norm1(x),high_freq_w_list,low_freq_w_list))
        x = x + self.drop_path(self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) * self.mlp(self.norm2(x)))
        return x

@ROTATED_BACKBONES.register_module()
class FESRFNet(BaseModule):
    def __init__(self, img_size=1024, in_channels=3, embed_dims=[64, 128, 256, 512],
                 mlp_ratios=[8, 8, 4, 4],freq_enhance_feature_size_list = None, drop=0., drop_path=0.1, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 depths=[4, 6, 3, 3], num_stages=4,
                 pretrained=None,
                 init_cfg=None,
                 norm_cfg=None):
        super().__init__(init_cfg=init_cfg)

        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be set at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is not None:
            raise TypeError('pretrained must be a str or None')
        self.depths = depths
        self.num_stages = num_stages
        self.getfreqw = GetFreqW()

        dpr = [x.item() for x in torch.linspace(0, drop_path, sum(depths))]  # stochastic depth decay rule
        cur = 0

        for i in range(num_stages):
            patch_embed = Downsampling(img_size=img_size if i == 0 else img_size // (2 ** (i + 1)),
                                            patch_size=7 if i == 0 else 3,
                                            stride=4 if i == 0 else 2,
                                            in_chans=in_channels if i == 0 else embed_dims[i - 1],
                                            embed_dim=embed_dims[i], norm_cfg=norm_cfg)

            block = nn.ModuleList([Block(
                in_channels=embed_dims[i], freq_enhance_feature_size_list=freq_enhance_feature_size_list,drop_path=dpr[cur + j],mlp_ratio=mlp_ratios[i], drop=drop, norm_cfg=norm_cfg)
                for j in range(depths[i])])
            norm = norm_layer(embed_dims[i])
            cur += depths[i]

            setattr(self, f"patch_embed{i + 1}", patch_embed)
            setattr(self, f"block{i + 1}", block)
            setattr(self, f"norm{i + 1}", norm)

    def init_weights(self):
        print('init cfg', self.init_cfg)
        if self.init_cfg is None:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=.02, bias=0.)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, val=1.0, bias=0.)
                elif isinstance(m, nn.Conv2d):
                    fan_out = m.kernel_size[0] * m.kernel_size[
                        1] * m.out_channels
                    fan_out //= m.groups
                    normal_init(
                        m, mean=0, std=math.sqrt(2.0 / fan_out), bias=0)
        else:
            super(FESRFNet, self).init_weights()

    def freeze_patch_emb(self):
        self.patch_embed1.requires_grad = False

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed1', 'pos_embed2', 'pos_embed3', 'pos_embed4', 'cls_token'}  # has pos_embed may be better

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        high_freq_w_list, low_freq_w_list = self.getfreqw(x)
        B = x.shape[0]
        outs = []
        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            block = getattr(self, f"block{i + 1}")
            norm = getattr(self, f"norm{i + 1}")
            x, H, W = patch_embed(x)
            for blk in block:
                x = blk(x,high_freq_w_list, low_freq_w_list)
            x = x.flatten(2).transpose(1, 2)
            x = norm(x)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs

    def forward(self, x):
        x = self.forward_features(x)
        # x = self.head(x)
        return x



class GetMultiHaar(nn.Module):
    def __init__(self, num_DWT=3):
        super(GetMultiHaar, self).__init__()
        self.num_DWT = num_DWT

        # 创建每一级的小波变换模块
        self.wtl_list = nn.ModuleList([DWTForward(J=1, wave='haar', mode='zero') for _ in range(num_DWT)])

    def forward(self, x):
        device = x.device

        # 确保小波变换模块在正确的设备上
        self.wtl_list = self.wtl_list.to(device)

        low_freq_list = []  # 存储每个尺度的低频
        high_freq_list = []  # 存储每个尺度的高频

        for wtl in self.wtl_list:
            # 执行小波变换
            LL, yh = wtl(x)  # yh 是包含各级高频分量的列表

            HL, LH, HH = yh[0][:, :, 0, ::], yh[0][:, :, 1, ::], yh[0][:, :, 2, ::]
            h = torch.cat([HL, LH, HH], dim=1)
            # 更新输入为低频部分，供下一级使用
            x = LL

            # 保存低频和高频特征
            low_freq_list.append(LL)
            high_freq_list.append(h)


        return low_freq_list, high_freq_list



class GetFreqW(nn.Module):
    def __init__(self, hidden_rate = 4):
        super(GetFreqW, self).__init__()
        self.hidden_rate = hidden_rate
        self.h_conv1 = nn.Conv2d(in_channels=3, out_channels=3*hidden_rate, kernel_size=3, stride=1, padding=1)  # 高频中间层
        self.h_conv2 = nn.Conv2d(in_channels=3*hidden_rate, out_channels=3, kernel_size=7, stride=1, padding=3)  # 输出3个高频对应的权重图
        self.l_conv1 = nn.Conv2d(in_channels=1, out_channels=1 * hidden_rate, kernel_size=3, stride=1,padding=1)  # 高频中间层
        self.l_conv2 = nn.Conv2d(in_channels=1 * hidden_rate, out_channels=1, kernel_size=7, stride=1,padding=3)  # 输出3个高频对应的权重图
        self.sigmoid = nn.Sigmoid()
        self.GetMultiHaar = GetMultiHaar()
        self.rgb_to_gray = rgb_to_gray

    def forward(self, x):
        x = self.rgb_to_gray(x)
        x_l, x_h = self.GetMultiHaar(x)

        low_freq_w_list = []
        high_freq_w_list = []

        for i in range(len(x_l)):
            l_weight = self.sigmoid(self.l_conv2(self.l_conv1(x_l[i])))
            freq_l_weight = x_l[i] * l_weight

            h_weight = self.sigmoid(self.h_conv2(self.h_conv1(x_h[i])))
            freq_h_weight = torch.sum((x_h[i] * h_weight), dim=1, keepdim=True)

            low_freq_w_list.append(freq_l_weight)
            high_freq_w_list.append(freq_h_weight)

        return  high_freq_w_list, low_freq_w_list

def rgb_to_gray(rgb_tensor):
    """
    输入:
        rgb_tensor - 形状为 [B, C, H, W] 的 RGB 张量 (C=3)
    输出:
        gray_tensor - 形状为 [B, 1, H, W] 的灰度张量
    """
    # 加权系数矩阵
    weights = torch.tensor([0.299, 0.587, 0.114], device=rgb_tensor.device)
    # 批量矩阵乘法
    gray = torch.einsum('bchw,c->bchw', rgb_tensor, weights).sum(dim=1, keepdim=True)
    return gray


def get_closest_weight(weight_list, target_size):
    for i in range(len(weight_list)):
        if weight_list[i].shape[2] == target_size:
            return weight_list[i]