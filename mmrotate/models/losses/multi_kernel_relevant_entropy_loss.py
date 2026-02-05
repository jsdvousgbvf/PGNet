import torch
import torch.nn as nn
import torch.nn.functional as F
from mmrotate.models.builder import ROTATED_LOSSES
from mmdet.models.losses.utils import weighted_loss
import torch
import torch.optim as optim

# 能跑的多核
# @weighted_loss
# def multi_kernel_entropy_loss(pred, target, sigma=[0.1, 1, 10], method='1-K'):
#     """
#     计算多尺度核相关熵损失 (Multi-Kernel Relevant Entropy Loss)
#     :param pred: (batch_size, num_features) 预测值
#     :param target: (batch_size, num_features) 目标值
#     :param sigma: 核函数的尺度参数
#     :param method: 选择损失计算方法 ('1-K', 'log', 'bce')
#     :return: (batch_size, num_features) 计算得到的损失
#     """
#     assert pred.shape == target.shape, f"Shape mismatch: {pred.shape} vs {target.shape}"

#     loss = 0
#     for s in sigma:
#         # 计算核函数 (在每个特征维度上)
#         kernel_pred = torch.exp(-torch.norm(pred - target, dim=-1, keepdim=True) ** 2 / (2 * s ** 2))
#         kernel_target = torch.ones_like(kernel_pred)

#         if method == '1-K':  # 直接使用 1-K 作为损失
#             loss += (1 - kernel_pred)
#         elif method == 'log':  # 负对数损失
#             loss += -torch.log(kernel_pred + 1e-8)  
#         elif method == 'bce':  # 交叉熵损失
#             loss += F.binary_cross_entropy(kernel_pred, kernel_target, reduction='none')  

#     return loss / len(sigma)  # 归一化损失

# @ROTATED_LOSSES.register_module()
# class MultiKernelRelevantEntropyLoss(nn.Module):

#     def __init__(self, reduction='mean', loss_weight=1.0, sigma=[0.1, 1, 10], method='1-K'):
#         super(MultiKernelRelevantEntropyLoss, self).__init__()
#         self.reduction = reduction
#         self.loss_weight = loss_weight
#         self.sigma = sigma
#         self.method = method

#     def forward(self,
#                 pred,
#                 target,
#                 weight=None,
#                 avg_factor=None,
#                 reduction_override=None):
#         assert reduction_override in (None, 'none', 'mean', 'sum')
#         reduction = reduction_override if reduction_override else self.reduction
        
#         # 计算损失
#         loss = self.loss_weight * multi_kernel_entropy_loss(
#             pred, target, weight, reduction=reduction, avg_factor=avg_factor, sigma=self.sigma, method=self.method
#         )
#         return loss





# 能跑的单核
# @weighted_loss
# def multi_kernel_entropy_loss(pred, target, sigma=1.0):
#     """
#     计算单尺度核相关熵损失 (Single-Kernel Relevant Entropy Loss)
#     :param pred: (batch_size, num_features) 预测值
#     :param target: (batch_size, num_features) 目标值
#     :param sigma: 核函数的尺度参数，默认为 1.0
#     :return: (batch_size, num_features) 计算得到的损失
#     """
#     assert pred.shape == target.shape, f"Shape mismatch: {pred.shape} vs {target.shape}"
    
#     # 计算核函数 (使用可调节的 sigma)
#     kernel_pred = torch.exp(-torch.norm(pred - target, dim=-1, keepdim=True) ** 2 / (2 * sigma ** 2))
    
#     # 根据阈值 0.3 选择损失计算方法
#     mask = (torch.abs(pred - target) > 0.3).float()
#     loss_1k = (1 - kernel_pred)  # 1-K 方式
#     loss_log = -torch.log(kernel_pred + 1e-8)  # 负对数方式
    
#     # 应用 mask 进行选择
#     loss = mask * loss_1k + (1 - mask) * loss_log
    
#     return loss

# @ROTATED_LOSSES.register_module()
# class MultiKernelRelevantEntropyLoss(nn.Module):

#     def __init__(self, reduction='mean', loss_weight=1.0, sigma=1.0):
#         super(MultiKernelRelevantEntropyLoss, self).__init__()
#         self.reduction = reduction
#         self.loss_weight = loss_weight
#         self.sigma = sigma

#     def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
#         assert reduction_override in (None, 'none', 'mean', 'sum')
#         reduction = reduction_override if reduction_override else self.reduction
        
#         # 计算损失
#         loss = self.loss_weight * multi_kernel_entropy_loss(
#             pred, target, weight, reduction=reduction, avg_factor=avg_factor, sigma=self.sigma
#         )
#         return loss







# 测试代码能跑的可学习多核，整体代码不知道能不能跑
@weighted_loss
def learnable_multi_kernel_entropy_loss(pred, target, sigma, alpha, entropy_reg_weight=0.1):
    """
    可学习多核熵相关损失
    :param pred: 预测值 (B, F)
    :param target: 目标值 (B, F)
    :param sigma: 可学习的尺度参数 (num_kernels,)
    :param alpha: 核融合权重 (num_kernels,)
    :param entropy_reg_weight: 熵正则项的权重系数
    :return: 每个样本的损失 (B, F)
    """
    num_kernels = sigma.shape[0]
    losses = []

    for i in range(num_kernels):
        sigma_i = torch.abs(sigma[i]) + 1e-6
        error = pred - target  
        kernel_pred = torch.exp(-torch.norm(error, dim=-1, keepdim=True) ** 2 / (2 * sigma_i ** 2))
        # mask = (torch.abs(error) > 0.3).float()
        # loss_1k = 1 - kernel_pred
        # loss_log = -torch.log(kernel_pred + 1e-8)
        # loss = mask * loss_1k + (1 - mask) * loss_log
        loss = -torch.log(kernel_pred + 1e-8)

        losses.append(loss)

    losses = torch.stack(losses, dim=0)  # (num_kernels, B, F)
    alpha_softmax = torch.softmax(alpha, dim=0)
    loss = torch.sum(alpha_softmax.view(-1, 1, 1) * losses, dim=0)

    # 熵正则
    entropy_reg = -torch.sum(alpha_softmax * torch.log(alpha_softmax + 1e-8))
    loss = loss + entropy_reg_weight * entropy_reg

    return loss


# ===============================
# Step 2: 包装为 Loss 类
# ===============================
if 'LearnableMultiKernelEntropyLoss' in ROTATED_LOSSES._module_dict:
    ROTATED_LOSSES._module_dict.pop('LearnableMultiKernelEntropyLoss')

@ROTATED_LOSSES.register_module()
class LearnableMultiKernelEntropyLoss(nn.Module):

    def __init__(self,
                 num_kernels=3,
                 init_sigma=[0.5, 1.0, 2.0],
                 entropy_reg_weight=0.1,
                 reduction='mean',
                 loss_weight=1.0):
        super(LearnableMultiKernelEntropyLoss, self).__init__()
        self.num_kernels = num_kernels
        self.entropy_reg_weight = entropy_reg_weight
        self.reduction = reduction
        self.loss_weight = loss_weight


        self.sigma = nn.Parameter(torch.tensor(init_sigma, dtype=torch.float32))  # (num_kernels,)
        self.alpha = nn.Parameter(torch.ones(num_kernels, dtype=torch.float32) / num_kernels)  # (num_kernels,)

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        reduction = reduction_override if reduction_override else self.reduction

        loss = self.loss_weight * learnable_multi_kernel_entropy_loss(
            pred,
            target,
            sigma=self.sigma,
            alpha=self.alpha,
            entropy_reg_weight=self.entropy_reg_weight,
            weight=weight,
            reduction=reduction,
            avg_factor=avg_factor
        )

        return loss




# if __name__ == "__main__":
#     torch.manual_seed(41)

#     batch_size = 8
#     num_features = 5
#     pred = torch.randn(batch_size, num_features, requires_grad=True)
#     target = torch.randn(batch_size, num_features)

#     loss_fn = LearnableMultiKernelEntropyLoss(num_kernels=3)
#     optimizer = optim.Adam(loss_fn.parameters(), lr=0.005)

#     print("初始参数：")
#     print(f"σ: {loss_fn.sigma.data}")
#     print(f"α: {torch.softmax(loss_fn.alpha, dim=0).data}")

#     for step in range(10000):
#         loss = loss_fn(pred, target)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         if step % 100 == 0:
#             print(f"\nStep {step}: Loss = {loss.item():.6f}")
#             print(f"σ: {loss_fn.sigma.data}")
#             print(f"α: {torch.softmax(loss_fn.alpha, dim=0).data}")



