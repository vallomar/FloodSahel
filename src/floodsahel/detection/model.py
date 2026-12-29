"""U-Net, masked loss, pixel metrics and the SAR thresholding baseline."""

from __future__ import annotations

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from floodsahel.detection.data import IGNORE


def build_unet(encoder: str = "resnet34", weights: str | None = "imagenet") -> torch.nn.Module:
    """U-Net with 2 inputs (VV, VH) and 1 output logit (water)."""
    weights = None if weights in (None, "none") else weights
    return smp.Unet(encoder, encoder_weights=weights, in_channels=2, classes=1)


def bce_dice(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE + Dice computed on valid pixels only (target != IGNORE)."""
    logits = logits.squeeze(1)
    keep = target != IGNORE
    if not keep.any():
        return logits.sum() * 0.0
    x, y = logits[keep], target[keep].float()
    p = torch.sigmoid(x)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(x, y) + dice


def confusion(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """[TP, FP, FN, TN] over valid pixels."""
    keep = target != IGNORE
    p, t = pred[keep].astype(bool), target[keep] == 1
    return np.array([(p & t).sum(), (p & ~t).sum(), (~p & t).sum(), (~p & ~t).sum()], dtype=np.int64)


def scores(cm: np.ndarray) -> dict:
    tp, fp, fn, tn = (int(v) for v in cm)

    def ratio(a, b):
        return a / b if b else None

    return {
        "iou": ratio(tp, tp + fp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist).astype(float)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * (s0 / w0 - (s0[-1] - s0) / w1) ** 2
    return float(centres[np.nanargmax(between[:-1])])


def otsu_water(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Baseline: water is dark in VH, so threshold VH with Otsu, chip by chip."""
    vh = img[1]
    if not valid.any():
        return np.zeros_like(valid)
    return (vh < otsu_threshold(vh[valid])) & valid
