"""
Level 2 Feature Extractor: Settled Educational State-Frame Selection.

Input: chronological L1 candidate frames (`candidate_frames/`) from `frame_cache`.
Target: `state_frame` = 1 if `role_type in {"state", "final"}` else 0.
No grouping_runs.json, no crops, no ViT/CNN.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from modules.features.pairwise_utils import (
    compute_edge_change,
    compute_set_jaccard_dist,
    compute_thumb_mad,
    compute_thumb_ssim_dist,
)

L2_M0_TEMPORAL = [
    "is_session_start",
    "is_session_end",
    "rel_session_pos",
    "prev_dt_sec",
    "log_prev_dt",
    "next_dt_sec",
    "log_next_dt",
    "dwell_ratio",
]

L2_M1_VISUAL = [
    "log_laplacian_var",
    "lap_vs_causal_mean",
    "lap_causal_quantile",
    "log_tenengrad_energy",
    "edge_density",
    "foreground_ink_ratio",
    "brightness_mean",
    "contrast_std",
]

L2_M2_OCR_LAYOUT = [
    "num_tokens",
    "unique_tokens",
    "token_dup_ratio",
    "num_boxes",
    "mean_conf",
    "min_conf",
    "std_conf",
    "has_ocr",
    "spatial_cells_count",
    "spatial_coverage_frac",
    "text_area_ratio",
    "bbox_height_median",
]

L2_M3_TRANSITION_CAUSAL = [
    "prev_d_ssim",
    "prev_pixel_mad",
    "prev_edge_change",
    "prev_d_ocr_jaccard",
    "prev_d_layout_iou",
    "prev_tokens_added",
    "prev_tokens_removed",
    "prev_tokens_net",
    "ocr_jitter_prev_flag",
    "trailing_5_mean_d_ssim",
    "z_prev_d_ssim",
]

L2_M3_TRANSITION_OFFLINE = [
    "next_d_ssim",
    "next_pixel_mad",
    "next_edge_change",
    "next_d_ocr_jaccard",
    "next_d_layout_iou",
    "next_tokens_added",
    "next_tokens_removed",
    "is_local_stability_valley",
]

L2_CAUSAL_FEATURES = (
    ["is_session_start", "prev_dt_sec", "log_prev_dt"]
    + L2_M1_VISUAL
    + L2_M2_OCR_LAYOUT
    + L2_M3_TRANSITION_CAUSAL
)

L2_ALL_FEATURES = L2_M0_TEMPORAL + L2_M1_VISUAL + L2_M2_OCR_LAYOUT + L2_M3_TRANSITION_CAUSAL + L2_M3_TRANSITION_OFFLINE

L2_FEATURE_GROUPS = {
    "M0_temporal": L2_M0_TEMPORAL,
    "M0_M1_visual": L2_M0_TEMPORAL + L2_M1_VISUAL,
    "M0_M1_M2_ocr": L2_M0_TEMPORAL + L2_M1_VISUAL + L2_M2_OCR_LAYOUT,
    "M0_M1_M2_M3_causal": L2_CAUSAL_FEATURES,
    "M0_M1_M2_M3_offline": L2_ALL_FEATURES,
}


class L2FeatureExtractor:
    """Extracts L2 State-Frame features for a single session from `frame_cache`."""

    @staticmethod
    def extract_session(
        cache_bundle: Dict,
        domain_type: str,
        gt_map: Optional[Dict[str, Dict]] = None,
    ) -> pd.DataFrame:
        frames: List[Dict] = cache_bundle.get("frames", [])
        thumbs_gray: np.ndarray = cache_bundle.get("thumbs_gray")
        thumbs_edge: np.ndarray = cache_bundle.get("thumbs_edge")
        n = len(frames)
        if n == 0:
            return pd.DataFrame()

        token_sets = [set(f.get("tokens", [])) for f in frames]
        cell_sets = [set(tuple(c) for c in f.get("spatial_cells", [])) for f in frames]

        # Precompute adjacent pairwise transitions (i-1 -> i)
        adj_d_ssim = np.zeros(n, dtype=np.float32)
        adj_mad = np.zeros(n, dtype=np.float32)
        adj_edge = np.zeros(n, dtype=np.float32)
        adj_d_ocr = np.zeros(n, dtype=np.float32)
        adj_d_layout = np.zeros(n, dtype=np.float32)
        adj_added = np.zeros(n, dtype=np.float32)
        adj_removed = np.zeros(n, dtype=np.float32)
        adj_dt = np.zeros(n, dtype=np.float32)

        for i in range(1, n):
            adj_d_ssim[i] = compute_thumb_ssim_dist(thumbs_gray[i - 1], thumbs_gray[i])
            adj_mad[i] = compute_thumb_mad(thumbs_gray[i - 1], thumbs_gray[i])
            adj_edge[i] = compute_edge_change(thumbs_edge[i - 1], thumbs_edge[i])
            adj_d_ocr[i] = compute_set_jaccard_dist(token_sets[i - 1], token_sets[i])
            adj_d_layout[i] = compute_set_jaccard_dist(cell_sets[i - 1], cell_sets[i])
            adj_added[i] = float(len(token_sets[i] - token_sets[i - 1]))
            adj_removed[i] = float(len(token_sets[i - 1] - token_sets[i]))
            adj_dt[i] = max(0.0, float(frames[i]["timestamp_sec"]) - float(frames[i - 1]["timestamp_sec"]))

        lap_history: List[float] = []
        d_ssim_history: List[float] = []
        rows: List[Dict] = []

        for i, f in enumerate(frames):
            fname = f["frame_filename"]
            lap_val = float(f.get("laplacian_var", 0.0))
            log_lap = float(np.log1p(max(0.0, lap_val)))
            lap_history.append(log_lap)

            causal_lap_mean = float(np.mean(lap_history))
            lap_vs_causal_mean = log_lap / (causal_lap_mean + 1e-6)
            lap_causal_quantile = float(np.mean(np.array(lap_history) <= log_lap))

            prev_dt = float(adj_dt[i]) if i > 0 else 0.0
            next_dt = float(adj_dt[i + 1]) if i + 1 < n else 0.0

            prev_d_ssim = float(adj_d_ssim[i]) if i > 0 else 0.0
            next_d_ssim = float(adj_d_ssim[i + 1]) if i + 1 < n else 0.0

            if i > 0:
                d_ssim_history.append(prev_d_ssim)
            trailing = d_ssim_history[-5:] if d_ssim_history else [0.0]
            trailing_5_mean = float(np.mean(trailing))
            trailing_5_std = float(np.std(trailing))
            z_prev_d_ssim = (prev_d_ssim - trailing_5_mean) / trailing_5_std if trailing_5_std > 1e-6 else 0.0

            prev_added = float(adj_added[i]) if i > 0 else float(len(token_sets[i]))
            prev_removed = float(adj_removed[i]) if i > 0 else 0.0
            prev_d_ocr = float(adj_d_ocr[i]) if i > 0 else 0.0
            ocr_jitter = 1.0 if (i > 0 and prev_d_ssim < 0.02 and prev_d_ocr > 0.25) else 0.0

            num_toks = int(f.get("num_tokens", 0))
            uniq_toks = int(f.get("unique_tokens", 0))
            cells_cnt = len(cell_sets[i])

            role = gt_map.get(fname, {}).get("role_type", "background") if gt_map is not None else "unknown"
            state_label = 1 if role in ("state", "final") else 0

            row = {
                "session_id": f["session_id"],
                "domain_type": domain_type,
                "frame_id": f["frame_id"],
                "frame_filename": fname,
                "timestamp_sec": float(f["timestamp_sec"]),
                "chronological_idx": int(f["chronological_idx"]),
                "state_frame": state_label,
                # M0
                "is_session_start": 1.0 if i == 0 else 0.0,
                "is_session_end": 1.0 if i == n - 1 else 0.0,
                "rel_session_pos": float(i / max(1, n - 1)),
                "prev_dt_sec": prev_dt,
                "log_prev_dt": float(np.log1p(prev_dt)),
                "next_dt_sec": next_dt,
                "log_next_dt": float(np.log1p(next_dt)),
                "dwell_ratio": float(next_dt / (prev_dt + 1e-3)) if i + 1 < n else 1.0,
                # M1
                "log_laplacian_var": log_lap,
                "lap_vs_causal_mean": lap_vs_causal_mean,
                "lap_causal_quantile": lap_causal_quantile,
                "log_tenengrad_energy": float(np.log1p(max(0.0, float(f.get("tenengrad_energy", 0.0))))),
                "edge_density": float(f.get("edge_density", 0.0)),
                "foreground_ink_ratio": float(f.get("foreground_ink_ratio", 0.0)),
                "brightness_mean": float(f.get("brightness_mean", 0.0)),
                "contrast_std": float(f.get("contrast_std", 0.0)),
                # M2
                "num_tokens": float(num_toks),
                "unique_tokens": float(uniq_toks),
                "token_dup_ratio": float(1.0 - (uniq_toks / max(1, num_toks))) if num_toks > 0 else 0.0,
                "num_boxes": float(f.get("num_boxes", 0)),
                "mean_conf": float(f.get("mean_conf", 0.0)),
                "min_conf": float(f.get("min_conf", 0.0)),
                "std_conf": float(f.get("std_conf", 0.0)),
                "has_ocr": 1.0 if num_toks > 0 else 0.0,
                "spatial_cells_count": float(cells_cnt),
                "spatial_coverage_frac": float(cells_cnt / 256.0),
                "text_area_ratio": float(f.get("text_area_ratio", 0.0)),
                "bbox_height_median": float(f.get("bbox_height_median", 0.0)),
                # M3 Causal
                "prev_d_ssim": prev_d_ssim,
                "prev_pixel_mad": float(adj_mad[i]) if i > 0 else 0.0,
                "prev_edge_change": float(adj_edge[i]) if i > 0 else 0.0,
                "prev_d_ocr_jaccard": prev_d_ocr,
                "prev_d_layout_iou": float(adj_d_layout[i]) if i > 0 else 0.0,
                "prev_tokens_added": prev_added,
                "prev_tokens_removed": prev_removed,
                "prev_tokens_net": prev_added - prev_removed,
                "ocr_jitter_prev_flag": ocr_jitter,
                "trailing_5_mean_d_ssim": trailing_5_mean,
                "z_prev_d_ssim": float(z_prev_d_ssim),
                # M3 Offline lookahead
                "next_d_ssim": next_d_ssim,
                "next_pixel_mad": float(adj_mad[i + 1]) if i + 1 < n else 0.0,
                "next_edge_change": float(adj_edge[i + 1]) if i + 1 < n else 0.0,
                "next_d_ocr_jaccard": float(adj_d_ocr[i + 1]) if i + 1 < n else 0.0,
                "next_d_layout_iou": float(adj_d_layout[i + 1]) if i + 1 < n else 0.0,
                "next_tokens_added": float(adj_added[i + 1]) if i + 1 < n else 0.0,
                "next_tokens_removed": float(adj_removed[i + 1]) if i + 1 < n else 0.0,
                "is_local_stability_valley": 1.0 if (i > 0 and i + 1 < n and next_d_ssim < prev_d_ssim) else 0.0,
            }
            rows.append(row)

        return pd.DataFrame(rows)

