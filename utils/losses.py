import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Focal Loss 针对红外小目标检测中的极端类别不平衡极其有效。
    它会降低简单背景样本的权重，专注于稀疏的小目标像素。
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: 控制正负样本权重的超参 (0.25 表示正样本权重更高)
            gamma: 控制难易样本挖掘的超参 (通常取 2.0)
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: Logits (未经过 Sigmoid), shape: [N, ...]
        # targets: 0 or 1, shape: [N, ...]
        
        # 为了数值稳定性，使用 binary_cross_entropy_with_logits
        # reduction='none' 是为了后续手动乘上 focal weight
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # p_t: 模型预测该像素属于真实类别的概率
        # 如果 target=1, p_t = sigmoid(x)
        # 如果 target=0, p_t = 1 - sigmoid(x)
        # 这里的巧妙写法利用了 BCE = -log(p_t) -> p_t = exp(-BCE)
        pt = torch.exp(-bce_loss)
        
        # Focal Loss 公式: -alpha * (1-pt)^gamma * log(pt)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(SoftDiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # 对 Logits 进行 Sigmoid 激活
        probs = torch.sigmoid(logits)
        
        # 将 Batch 和 Time 维度展平，计算全局 Dice 或者每个样本的 Dice
        # 这里选择展平所有维度除 Batch 外，计算每个样本的 Dice 然后平均
        num = targets.size(0) # Batch size
        
        probs_flat = probs.view(num, -1)
        targets_flat = targets.view(num, -1)
        
        intersection = (probs_flat * targets_flat).sum(1)
        union = probs_flat.sum(1) + targets_flat.sum(1)
        
        # Dice coefficient
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        
        # Loss = 1 - Dice
        return 1 - dice.mean()

class CombinedLoss(nn.Module):
    def __init__(self, focal_weight=10.0, dice_weight=1.0):
        """
        Args:
            focal_weight: Focal Loss 的权重。对于小目标，建议设大一点(如 10.0)，因为 BCE 数值通常很小。
            dice_weight: Dice Loss 的权重。
        """
        super(CombinedLoss, self).__init__()
        self.focal = FocalLoss(alpha=0.25, gamma=2.0)
        self.dice = SoftDiceLoss(smooth=1e-5)
        
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        # 确保 target 是 float 类型
        if targets.dtype != torch.float32:
            targets = targets.float()

        loss_focal = self.focal(logits, targets)
        loss_dice = self.dice(logits, targets)
        
        # 这里的权重配比可以根据实验调整
        # Focal 负责让模型“看见”目标，Dice 负责让目标“形状”更准
        total_loss = self.focal_weight * loss_focal + self.dice_weight * loss_dice
        
        return total_loss
