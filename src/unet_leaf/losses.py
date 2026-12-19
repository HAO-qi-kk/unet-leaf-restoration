import torch
from torch import nn
import torch.nn.functional as F


def _soft_dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    probs = probs.flatten(1)
    targets = targets.flatten(1)
    intersection = (probs * targets).sum(dim=1)
    denom = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return (1.0 - dice).mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, dice_weight=0.8, eps=1e-6):
        super().__init__()
        self.dice_weight = dice_weight
        self.eps = eps
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        targets = targets.to(logits.dtype)
        bce_loss = self.bce(logits, targets)
        dice_loss = _soft_dice_loss(logits, targets, self.eps)
        return bce_loss + self.dice_weight * dice_loss


class FocalDiceLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, dice_weight=1.0, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, logits, targets):
        targets = targets.to(logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal = alpha_t * (1.0 - p_t).pow(self.gamma) * bce
        focal_loss = focal.mean()
        dice_loss = _soft_dice_loss(logits, targets, self.eps)
        return focal_loss + self.dice_weight * dice_loss


class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits, targets):
        targets = targets.to(logits.dtype)
        probs = torch.sigmoid(logits).flatten(1)
        targets = targets.flatten(1)
        tp = (probs * targets).sum(dim=1)
        fp = (probs * (1.0 - targets)).sum(dim=1)
        fn = ((1.0 - probs) * targets).sum(dim=1)
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        return (1.0 - tversky).mean()


def build_loss(name, **kwargs):
    key = name.lower()
    if key == "bce_dice":
        return BCEDiceLoss(**kwargs)
    if key == "focal_dice":
        return FocalDiceLoss(**kwargs)
    if key == "tversky":
        return TverskyLoss(**kwargs)
    raise ValueError(f"Unknown loss: {name}")
