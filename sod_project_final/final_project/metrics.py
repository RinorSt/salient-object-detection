"""
metrics.py
==========
Standalone metric functions shared by train.py and evaluate.py.
Keeping them here avoids circular imports.
"""

import torch


def compute_metrics(pred: torch.Tensor,
                    target: torch.Tensor,
                    threshold: float = 0.5,
                    smooth: float = 1e-6) -> dict:
    """
    Compute IoU, Precision, Recall, F1, MAE for a batch.

    Args:
        pred      : (B, 1, H, W) probabilities in [0, 1]
        target    : (B, 1, H, W) binary ground truth in {0, 1}
        threshold : binarisation threshold

    Returns:
        dict with float values averaged over the batch
    """
    pred_bin = (pred > threshold).float()

    p = pred_bin.view(pred.size(0), -1)
    t = target.view(target.size(0), -1)

    tp = (p * t).sum(dim=1)
    fp = (p * (1 - t)).sum(dim=1)
    fn = ((1 - p) * t).sum(dim=1)

    precision = (tp + smooth) / (tp + fp + smooth)
    recall    = (tp + smooth) / (tp + fn + smooth)
    f1        = 2 * precision * recall / (precision + recall + smooth)
    iou       = (tp + smooth) / (tp + fp + fn + smooth)
    mae       = (pred - target).abs().mean(dim=[1, 2, 3])

    return {
        'iou':       iou.mean().item(),
        'precision': precision.mean().item(),
        'recall':    recall.mean().item(),
        'f1':        f1.mean().item(),
        'mae':       mae.mean().item(),
    }
