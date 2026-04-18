"""
evaluator.py — SmartBG Remover Evaluation Module

Computes segmentation quality metrics (IoU, precision, recall, F1, Dice,
edge sharpness) for predicted vs ground-truth masks.
"""

import base64
import io
import math
from typing import List

import cv2
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# ─── Single-mask evaluation ────────────────────────────────────────────────────

def evaluate_mask(
    predicted_mask: np.ndarray,
    ground_truth_mask: np.ndarray,
) -> dict:
    """
    Compute segmentation quality metrics between a predicted mask and a
    ground-truth mask.

    Both masks should be binary (0 / 1) uint8 arrays of the same shape.
    If shapes differ the predicted mask is resized to match ground truth.

    Returns:
        {
            "iou_score":            float,
            "precision":            float,
            "recall":               float,
            "f1_score":             float,
            "dice_coefficient":     float,
            "edge_sharpness_score": float,
        }
    """
    # --- normalise inputs ---
    pred = _to_binary(predicted_mask)
    gt   = _to_binary(ground_truth_mask)

    if pred.shape != gt.shape:
        pred = cv2.resize(
            pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST
        )

    pred_flat = pred.flatten().astype(bool)
    gt_flat   = gt.flatten().astype(bool)

    tp = float(np.logical_and(pred_flat,  gt_flat).sum())
    fp = float(np.logical_and(pred_flat,  ~gt_flat).sum())
    fn = float(np.logical_and(~pred_flat, gt_flat).sum())

    # IoU
    union = tp + fp + fn
    iou   = tp / union if union > 0.0 else 0.0

    # Precision & Recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # F1
    f1_denom = precision + recall
    f1       = (2 * precision * recall) / f1_denom if f1_denom > 0 else 0.0

    # Dice (= F1 for binary masks)
    dice_denom = 2 * tp + fp + fn
    dice       = (2 * tp) / dice_denom if dice_denom > 0 else 0.0

    # Edge sharpness — Canny edge density on the predicted mask
    edge_sharpness = _edge_sharpness(pred)

    return {
        "iou_score":            round(iou,            4),
        "precision":            round(precision,       4),
        "recall":               round(recall,          4),
        "f1_score":             round(f1,              4),
        "dice_coefficient":     round(dice,            4),
        "edge_sharpness_score": round(edge_sharpness,  4),
    }


# ─── Batch evaluation ──────────────────────────────────────────────────────────

def batch_evaluate(
    image_list: List[str],
    mask_list:  List[tuple],
) -> dict:
    """
    Run evaluate_mask on multiple (predicted, ground_truth) mask pairs.

    Args:
        image_list: List of image identifiers / file names (used only as labels).
        mask_list:  Parallel list of (predicted_mask, ground_truth_mask) tuples,
                    where each mask is a binary np.ndarray.

    Returns:
        {
            "per_image":  [ { "image": str, **metrics } ],
            "averages":   { **avg_metrics },
            "chart_b64":  str  # base64-encoded PNG of IoU bar chart
        }
    """
    per_image_results = []
    for label, (pred, gt) in zip(image_list, mask_list):
        metrics = evaluate_mask(pred, gt)
        per_image_results.append({"image": label, **metrics})

    # Compute averages
    metric_keys = ["iou_score", "precision", "recall", "f1_score",
                   "dice_coefficient", "edge_sharpness_score"]
    averages = {}
    for key in metric_keys:
        vals = [r[key] for r in per_image_results]
        averages[key] = round(sum(vals) / len(vals), 4) if vals else 0.0

    # Build bar chart
    chart_b64 = _build_iou_chart(
        labels=[r["image"] for r in per_image_results],
        iou_scores=[r["iou_score"] for r in per_image_results],
    )

    return {
        "per_image": per_image_results,
        "averages":  averages,
        "chart_b64": chart_b64,
    }


# ─── Helpers ───────────────────────────────────────────────────────────────────

def _to_binary(mask: np.ndarray) -> np.ndarray:
    """Convert an arbitrary mask array to a uint8 binary (0/1) array."""
    if mask.dtype == bool:
        return mask.astype(np.uint8)
    # Handles 0-255 grayscale masks
    arr = mask.astype(np.float32)
    threshold = arr.max() / 2.0 if arr.max() > 1.0 else 0.5
    return (arr > threshold).astype(np.uint8)


def _edge_sharpness(binary_mask: np.ndarray) -> float:
    """
    Compute an edge sharpness score as the density of Canny edges
    relative to the total mask foreground area.

    Higher value  ⟹  crisper, more detailed silhouette edges.
    Value clamped to [0, 1].
    """
    mask_uint8 = (binary_mask * 255).astype(np.uint8)
    edges = cv2.Canny(mask_uint8, threshold1=50, threshold2=150)
    edge_pixels = float(edges.sum() / 255)
    foreground   = float(binary_mask.sum())
    if foreground == 0:
        return 0.0
    # Normalise by a reasonable upper bound (perimeter of a circle ~= sqrt(4πA))
    perimeter_bound = math.sqrt(4 * math.pi * foreground)
    score = min(edge_pixels / perimeter_bound, 1.0) if perimeter_bound > 0 else 0.0
    return round(score, 4)


def _build_iou_chart(labels: List[str], iou_scores: List[float]) -> str:
    """Render a bar chart of IoU scores and return it as a base64 PNG string."""
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.8 + 2), 4))

    colours = [
        "#22C55E" if s >= 0.8 else ("#F59E0B" if s >= 0.5 else "#EF4444")
        for s in iou_scores
    ]
    bars = ax.bar(labels, iou_scores, color=colours, edgecolor="white", linewidth=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("IoU Score", fontsize=11)
    ax.set_title("IoU Score per Image", fontsize=13, fontweight="bold")
    ax.axhline(0.8, color="#22C55E", linewidth=1, linestyle="--", alpha=0.6, label="Good (≥ 0.8)")
    ax.axhline(0.5, color="#F59E0B", linewidth=1, linestyle="--", alpha=0.6, label="Fair (≥ 0.5)")
    ax.legend(fontsize=9)
    ax.set_facecolor("#F8F7FF")
    fig.patch.set_facecolor("#FFFFFF")

    for bar, score in zip(bars, iou_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{score:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)

    return base64.b64encode(buf.read()).decode("utf-8")
