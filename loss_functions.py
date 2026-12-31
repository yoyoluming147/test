import torch.nn as nn
import torch
import torch.nn.functional as F

class MaskedLoss_MAE(nn.Module):
    def __init__(self, threshold=10.0):
        super(MaskedLoss_MAE, self).__init__()
        self.threshold = threshold

    def forward(self, pred, target):
        # 创建掩码：target >= threshold 的位置为 True
        mask = target >= self.threshold
        
        # 只保留满足条件的位置
        masked_pred = pred[mask]
        masked_target = target[mask]
        
        # 如果没有满足条件的元素，返回 0（避免 nan）
        if masked_pred.numel() == 0:
            return torch.tensor(0.0, device=pred.device)
        
        # 计算 L1 损失
        loss = torch.mean(torch.abs(masked_pred - masked_target))
        return loss


class MaskedLoss_MAPE(nn.Module):
    def __init__(self, threshold=10.0):
        super(MaskedLoss_MAPE, self).__init__()
        self.threshold = threshold

    def forward(self, pred, target):
        # 创建掩码：target >= threshold 的位置为 True
        mask = target >= self.threshold
        
        # 只保留满足条件的位置
        masked_pred = pred[mask]
        masked_target = target[mask]
        
        # 如果没有满足条件的元素，返回 0（避免 nan）
        if masked_pred.numel() == 0:
            return torch.tensor(0.0, device=pred.device)
        
        # 1. 计算基础的 MAPE 损失
        absolute_percentage_error = torch.abs((masked_pred - masked_target) / masked_target)
        
        # 2. 计算 Log 权重（target 越大，权重越高，适合峰值优化）
        # 使用 torch.log1p(x) 等价于 torch.log(x + 1)，对低数值更稳定
        weights = torch.log(2.71828 + masked_target)
        weights = weights**2
        
        # 3. 施加权重并求平均
        weighted_loss = torch.mean(absolute_percentage_error * weights)
        
        return weighted_loss


class WeightedMAELoss(nn.Module):
    def __init__(self, eps=1e-6):
        super(WeightedMAELoss, self).__init__()
        self.eps = eps

    def forward(self, pred, target):
        weights = torch.log(torch.tensor(2.71828, device=pred.device) + target)
        loss = torch.mean(weights * torch.abs(pred - target))
        return loss


class WeightedMAPELoss(nn.Module):
    def __init__(self, eps=1e-6):
        super(WeightedMAPELoss, self).__init__()
        self.eps = eps

    def forward(self, pred, target):
        weights = torch.log(torch.tensor(2.71828, device=pred.device) + target)
        weights = weights ** 2
        mape = torch.abs((pred - target) / (target + self.eps))
        loss = torch.mean(weights * mape)
        return loss


class WAPELoss(nn.Module):
    """
    WAPE (Weighted Absolute Percentage Error)
    = sum(|pred - target|) / sum(|target|)
    对低值样本更鲁棒，适合流量预测。
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        loss = torch.sum(torch.abs(pred - target)) / (torch.sum(torch.abs(target)) + self.eps)
        return loss


class MaskedFocalLoss(nn.Module):
    def __init__(self, threshold=150, alpha=0.5, gamma=2.0, 
                 peak_weight=3.0, smooth=1e-6):
        """
        洪峰Focal Loss
        
        Args:
            threshold: 洪峰阈值
            alpha: 基础权重
            gamma: 聚焦参数
            peak_weight: 洪峰额外权重（用于放大洪峰重要性）
            smooth: 数值稳定性参数
        """
        super(MaskedFocalLoss, self).__init__()
        self.threshold = threshold
        self.alpha = alpha
        self.gamma = gamma
        self.peak_weight = peak_weight
        self.smooth = smooth

    def forward(self, pred, target):
        # 创建掩码
        mask = target >= self.threshold
        
        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        
        # 提取洪峰样本
        masked_pred = pred[mask]
        masked_target = target[mask]
        
        # 计算误差
        abs_error = torch.abs(masked_pred - masked_target)
        
        # 相对误差（考虑洪峰量级）
        rel_error = abs_error / (masked_target + self.smooth)
        
        # 使用tanh将误差映射到[0,1]
        p = torch.tanh(rel_error)
        
        # Focal权重：回归任务中误差越大(p越大)，困难样本权重应该越高
        focal_weight = self.alpha * (p ** self.gamma)
        
        # 优化洪峰权重放大（避免超大洪峰被硬锁死在10.0）
        # 使用 log1p 让超大洪峰的权重平滑线性/对数增长，避免单点梯度爆炸
        peak_scale = 1.0 + self.peak_weight * torch.log1p(masked_target / self.threshold - 1.0)
        
        # 最终权重
        final_weight = focal_weight * peak_scale
        
        # 如果没有满足条件的元素，返回 0
        if final_weight.numel() == 0:
            return torch.tensor(0.0, device=pred.device)
        
        # 加权损失
        loss = torch.mean(final_weight * abs_error)
        
        return loss


class MaskedSmoothL1Loss(nn.Module):
    def __init__(self, threshold=175.0, beta=30.0, peak_weight=3.0):
        """
        Smooth L1 Loss
        
        Args:
            threshold: 洪峰阈值（根据你的数据，建议100-200）
            beta: Smooth L1的切换点
            peak_weight: 洪峰样本的额外权重
        """
        super(MaskedSmoothL1Loss, self).__init__()
        self.threshold = threshold
        self.beta = beta
        self.peak_weight = peak_weight
        
    def forward(self, pred, target):
        # 创建洪峰掩码
        mask = target >= self.threshold
        
        # 计算Smooth L1 Loss
        diff = torch.abs(pred - target)
        smooth_l1 = torch.where(
            diff < self.beta,
            0.5 * diff ** 2 / self.beta,
            diff - 0.5 * self.beta
        )
        
        # 对洪峰样本加权
        weights = torch.ones_like(target)
        weights[mask] = self.peak_weight
        # 如果没有满足条件的元素，返回 0（避免 nan）
        if weights.numel() == 0:
            return torch.tensor(0.0, device=pred.device)
        # 加权损失
        loss = (smooth_l1 * weights).mean()
        
        return loss


class SingleChannelHydroLoss(nn.Module):
    def __init__(self, lambda_rank=0.1, max_items=128, eps=1e-6):
        """
        专为单通道流量输出设计的组合损失（零模型结构修改）
        由于模型不支持输出p（概率）、π（混合权重）、μ（对数均值）、σ（对数标准差）。让gemini改成了这个版本
        Args:
            lambda_rank: 排序损失的权重，可根据数值量级调节
            max_items: 参与排序的最大样本数
        """
        super(SingleChannelHydroLoss, self).__init__()
        self.lambda_rank = lambda_rank
        self.max_items = max_items
        self.eps = eps
        
    def forward(self, pred, target):
        # =========================================================
        # 1. 对数空间平滑 L1 (模拟 LogNormal 的长尾压缩特性)
        # =========================================================
        # 通过 log1p (log(x+1)) 把流量从几千压缩到个位数，解决洪峰过冲和低水期躺平
        log_pred = torch.log1p(torch.clamp(pred, min=0.0))
        log_target = torch.log1p(torch.clamp(target, min=0.0))
        
        # 在对数空间计算 Smooth L1
        # 此时低水期（如 16->41）和高水期（如 1100->2200）的相对误差权重是对等的
        base_loss = F.smooth_l1_loss(log_pred, log_target, beta=0.1, reduction='mean')
        
        # =========================================================
        # 2. 单通道平替版：强度尾部排序损失 (Intensity Tail Ranking)
        # =========================================================
        # 这一段完全保留了你发给我的 F3 核心排序逻辑，但直接用你的 pred 作为 score
        score = pred.reshape(-1)
        y = target.float().reshape(-1)
        
        positive_idx = torch.nonzero(y > self.eps, as_tuple=False).flatten()
        if positive_idx.numel() < 1 or y.numel() < 2:
            return base_loss
            
        # 筛选高流量样本
        max_high_items = max(1, self.max_items // 2)
        if positive_idx.numel() > max_high_items:
            positive_values = y[positive_idx]
            high_idx = positive_idx[torch.topk(positive_values, max_high_items).indices]
        else:
            high_idx = positive_idx
            
        # 筛选低流量候选
        low_idx = torch.nonzero(y < y[high_idx].max() - self.eps, as_tuple=False).flatten()
        if low_idx.numel() == 0:
            return base_loss
            
        if low_idx.numel() > self.max_items:
            low_idx = low_idx[torch.topk(score[low_idx], self.max_items).indices]
            
        high_score = score[high_idx].unsqueeze(1)
        low_score = score[low_idx].unsqueeze(0)
        high_y = y[high_idx].unsqueeze(1)
        low_y = y[low_idx].unsqueeze(0)
        
        gap = (high_y - low_y).clamp_min(self.eps)
        valid_pair = gap > self.eps
        if not torch.any(valid_pair):
            return base_loss
            
        pair_weight = gap.detach()
        pair_weight = pair_weight / pair_weight[valid_pair].mean().clamp_min(self.eps)
        margin = 0.25 * gap.detach()
        
        # 约束：大流量格点的预测值 - 小流量格点的预测值 >= margin
        score_diff = high_score - low_score
        pair_loss = pair_weight * F.softplus(margin - score_diff)
        rank_loss = pair_loss[valid_pair].mean()
        
        # 组合最终损失
        total_loss = base_loss + float(self.lambda_rank) * rank_loss
        return total_loss



class SingleChannelTweedieLoss(nn.Module):
    def __init__(self, p=1.15, lambda_rank=0.1, max_items=128, eps=1e-6):
        """
        单通道 Tweedie (复合泊松-伽马) 损失
        Args:
            p: Tweedie 变换指数，必须在 (1, 2) 之间。1.5 通常是水文/降雨预测的黄金分割点。
        """
        super().__init__()
        assert 1 < p < 2, "Tweedie p 必须在 1 和 2 之间"
        self.p = p
        self.lambda_rank = lambda_rank
        self.max_items = max_items
        self.eps = eps

    def forward(self, pred, target):
        # Tweedie 均值 mu 必须严格大于 0
        mu = F.softplus(pred) + self.eps
        y = target.float()

        # Tweedie 负对数似然公式平替
        # -log L = (y * mu^(1-p)) / (1-p) - (mu^(2-p)) / (2-p)
        # 当 y=0 时，第一项消失，第二项驱使 mu 走向 0；当 y>0 时，第一项拉扯 mu 靠近 y
        loss_tweedie = - (y * torch.pow(mu, 1 - self.p)) / (1 - self.p) + (torch.pow(mu, 2 - self.p)) / (2 - self.p)
        base_loss = loss_tweedie.mean()

        # =========================================================
        # 2. 强度尾部排序损失 (保持一致)
        # =========================================================
        score = pred.reshape(-1)
        y_flat = y.reshape(-1)
        
        positive_idx = torch.nonzero(y_flat > self.eps, as_tuple=False).flatten()
        if positive_idx.numel() < 1 or y_flat.numel() < 2:
            return base_loss
            
        max_high_items = max(1, self.max_items // 2)
        if positive_idx.numel() > max_high_items:
            positive_values = y_flat[positive_idx]
            high_idx = positive_idx[torch.topk(positive_values, max_high_items).indices]
        else:
            high_idx = positive_idx
            
        low_idx = torch.nonzero(y_flat < y_flat[high_idx].max() - self.eps, as_tuple=False).flatten()
        if low_idx.numel() == 0:
            return base_loss
            
        if low_idx.numel() > self.max_items:
            # 这里的 score [low_idx] 排序可以让你保留相对高低关系
            low_idx = low_idx[torch.topk(score[low_idx], self.max_items).indices]
            
        high_score = score[high_idx].unsqueeze(1)
        low_score = score[low_idx].unsqueeze(0)
        high_y = y_flat[high_idx].unsqueeze(1)
        low_y = y_flat[low_idx].unsqueeze(0)
        
        gap = (high_y - low_y).clamp_min(self.eps)
        valid_pair = gap > self.eps
        if not torch.any(valid_pair):
            return base_loss
            
        pair_weight = gap.detach()
        pair_weight = pair_weight / pair_weight[valid_pair].mean().clamp_min(self.eps)
        margin = 0.25 * gap.detach()
        
        score_diff = high_score - low_score
        pair_loss = pair_weight * F.softplus(margin - score_diff)
        rank_loss = pair_loss[valid_pair].mean()
        
        return base_loss + self.lambda_rank * rank_loss


class FloodAwareLoss(nn.Module):
    """
    洪水感知损失: 在基础损失之上，对高流量(洪水峰值)样本施加额外权重。
    """
    def __init__(self, base_loss, peak_threshold=100.0, peak_weight=3.0):
        super().__init__()
        self.base_loss = base_loss
        self.peak_threshold = peak_threshold
        self.peak_weight = peak_weight

    def forward(self, pred, target):
        base = self.base_loss(pred, target)

        mask = target >= self.peak_threshold
        if mask.sum() == 0:
            return base

        peak_loss = torch.mean(torch.abs(pred[mask] - target[mask]))
        return base + self.peak_weight * peak_loss


class CombinedLoss(nn.Module):
    """
    组合损失: 基础损失 + peak_weight * 峰值损失
    用于将全量损失(如Tweedie)与峰值损失(如MaskedFocalLoss)组合。
    """
    def __init__(self, base_loss, peak_loss, peak_weight=1.0):
        super().__init__()
        self.base_loss = base_loss
        self.peak_loss = peak_loss
        self.peak_weight = peak_weight

    def forward(self, pred, target):
        base = self.base_loss(pred, target)
        peak = self.peak_loss(pred, target)
        return base + self.peak_weight * peak


class MaskedLoss_MAPE_origin(nn.Module):
    def __init__(self, threshold=10.0):
        super(MaskedLoss_MAPE_origin, self).__init__()
        self.threshold = threshold

    def forward(self, pred, target):
        # 创建掩码：target >= threshold 的位置为 True
        mask = target >= self.threshold
        
        # 只保留满足条件的位置
        masked_pred = pred[mask]
        masked_target = target[mask]
        
        # 如果没有满足条件的元素，返回 0（避免 nan）
        if masked_pred.numel() == 0:
            return torch.tensor(0.0, device=pred.device)
        
        # 计算 L1 损失
        loss = torch.mean(torch.abs((masked_pred - masked_target)/masked_target))
        return loss
