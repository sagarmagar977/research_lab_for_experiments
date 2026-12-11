"""Shared pairwise visual, OCR, and spatial-layout metrics for L2 and L3."""

from typing import Set, Tuple
import numpy as np
from skimage.metrics import structural_similarity


def compute_thumb_ssim_dist(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Return 1 - SSIM in [0, 1] on 64x36 uint8 thumbnails."""
    try:
        sim = float(structural_similarity(img_a, img_b, data_range=255))
        return float(np.clip(1.0 - sim, 0.0, 1.0))
    except Exception:
        return 0.0


def compute_thumb_mad(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Return normalized mean absolute pixel difference in [0, 1]."""
    return float(np.mean(np.abs(img_a.astype(np.float32) - img_b.astype(np.float32))) / 255.0)


def compute_edge_change(edge_a: np.ndarray, edge_b: np.ndarray) -> float:
    """Return normalized mean absolute edge-map difference in [0, 1]."""
    return float(np.mean(np.abs(edge_a.astype(np.float32) - edge_b.astype(np.float32))) / 255.0)


def compute_set_jaccard_dist(set_a: Set, set_b: Set) -> float:
    """Return Jaccard distance 1 - |A∩B|/|A∪B|; 0.0 when both sets are empty."""
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return float(1.0 - (len(set_a & set_b) / union))


def compute_ocr_containment(src_tokens: Set[str], dst_tokens: Set[str]) -> Tuple[float, float]:
    """
    Return (preservation, loss) of `src_tokens` inside `dst_tokens`.
    If `src_tokens` is empty, preservation=1.0, loss=0.0.
    """
    if not src_tokens:
        return 1.0, 0.0
    preserved = len(src_tokens & dst_tokens) / len(src_tokens)
    return float(preserved), float(1.0 - preserved)

