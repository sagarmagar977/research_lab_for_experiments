"""
Level 3 Feature Extractor: Cumulative Final-Keyframe Selection.

Input: chronological L2 state frames (`state_keyframe/` or L2-predicted states).
Target: `final_frame` = 1 if `role_type == "final"` else 0.
No grouping_runs.json, no crops, no ViT/CNN.
"""

from typing import Dict, List, Optional, Set
import numpy as np
import pandas as pd

from modules.features.pairwise_utils import (
    compute_ocr_containment,
    compute_set_jaccard_dist,
    compute_thumb_ssim_dist,
)

L3_F0_QUALITY = [
    "num_tokens",
    "unique_tokens",
    "num_boxes",
    "mean_conf",
    "spatial_cells_count",
    "spatial_coverage_frac",
    "edge_density",
    "foreground_ink_ratio",
    "log_laplacian_var",
]

L3_F1_LOCAL_STATE_TRANS = [
    "is_first_state",
    "is_last_state",
    "state_dt_prev",
    "state_dt_next",
    "prev_state_d_ssim",
    "next_state_d_ssim",
    "prev_state_ocr_jaccard_dist",
    "next_state_ocr_jaccard_dist",
    "prev_state_layout_iou_dist",
    "next_state_layout_iou_dist",
    "prev_state_ocr_preservation",
    "prev_state_ocr_loss",
    "next_state_ocr_preservation",
    "next_state_ocr_loss",
]

L3_F2_CUMULATIVE_MEMORY = [
    "novel_tokens_vs_session",
    "novel_token_ratio_vs_session",
    "novel_cells_vs_session",
    "novel_cell_ratio_vs_session",
    "max_prev_state_ocr_sim",
    "max_prev_state_ssim",
    "tokens_vs_running_max",
    "rel_state_pos",
]

L3_F3_FORWARD_ERASURE = [
    "max_fwd_ocr_containment",
    "max_fwd_layout_containment",
    "max_fwd_ssim",
    "frames_remaining_in_states",
]

L3_ALL_FEATURES = L3_F0_QUALITY + L3_F1_LOCAL_STATE_TRANS + L3_F2_CUMULATIVE_MEMORY + L3_F3_FORWARD_ERASURE

L3_FEATURE_GROUPS = {
    "F0_quality": L3_F0_QUALITY,
    "F0_F1_local_trans": L3_F0_QUALITY + L3_F1_LOCAL_STATE_TRANS,
    "F0_F1_F2_cumulative": L3_F0_QUALITY + L3_F1_LOCAL_STATE_TRANS + L3_F2_CUMULATIVE_MEMORY,
    "F0_F1_F2_F3_all": L3_ALL_FEATURES,
}


class L3FeatureExtractor:
    """Extracts L3 Final-Keyframe features over a chronological L2 state sequence."""

    @staticmethod
    def extract_session(
        cache_bundle: Dict,
        state_filenames: List[str],
        domain_type: str,
        gt_map: Optional[Dict[str, Dict]] = None,
    ) -> pd.DataFrame:
        all_frames: List[Dict] = cache_bundle.get("frames", [])
        thumbs_gray: np.ndarray = cache_bundle.get("thumbs_gray")
        if not all_frames or not state_filenames:
            return pd.DataFrame()

        state_set = set(state_filenames)
        selected = [(idx, f) for idx, f in enumerate(all_frames) if f["frame_filename"] in state_set]
        m = len(selected)
        if m == 0:
            return pd.DataFrame()

        token_sets = [set(f.get("tokens", [])) for _, f in selected]
        cell_sets = [set(tuple(c) for c in f.get("spatial_cells", [])) for _, f in selected]
        state_thumbs = [thumbs_gray[orig_idx] for orig_idx, _ in selected]

        # Precompute pairwise state-to-state SSIM similarity (1 - d_ssim) for F2/F3
        sim_matrix = np.ones((m, m), dtype=np.float32)
        for i in range(m):
            for j in range(i + 1, m):
                sim = 1.0 - compute_thumb_ssim_dist(state_thumbs[i], state_thumbs[j])
                sim_matrix[i, j] = sim
                sim_matrix[j, i] = sim

        cum_tokens: Set[str] = set()
        cum_cells: Set = set()
        running_max_tokens = 1

        rows: List[Dict] = []
        for k, (orig_idx, f) in enumerate(selected):
            fname = f["frame_filename"]
            curr_toks = token_sets[k]
            curr_cells = cell_sets[k]
            num_toks = int(f.get("num_tokens", 0))
            uniq_toks = int(f.get("unique_tokens", 0))
            cells_cnt = len(curr_cells)
            running_max_tokens = max(running_max_tokens, uniq_toks)

            # F1: Local state transitions
            if k > 0:
                prev_dt = max(0.0, float(f["timestamp_sec"]) - float(selected[k - 1][1]["timestamp_sec"]))
                prev_d_ssim = float(1.0 - sim_matrix[k - 1, k])
                prev_d_ocr = compute_set_jaccard_dist(token_sets[k - 1], curr_toks)
                prev_d_layout = compute_set_jaccard_dist(cell_sets[k - 1], curr_cells)
                prev_pres, prev_loss = compute_ocr_containment(token_sets[k - 1], curr_toks)
            else:
                prev_dt, prev_d_ssim, prev_d_ocr, prev_d_layout, prev_pres, prev_loss = 0.0, 0.0, 0.0, 0.0, 1.0, 0.0

            if k + 1 < m:
                next_dt = max(0.0, float(selected[k + 1][1]["timestamp_sec"]) - float(f["timestamp_sec"]))
                next_d_ssim = float(1.0 - sim_matrix[k, k + 1])
                next_d_ocr = compute_set_jaccard_dist(curr_toks, token_sets[k + 1])
                next_d_layout = compute_set_jaccard_dist(curr_cells, cell_sets[k + 1])
                next_pres, next_loss = compute_ocr_containment(curr_toks, token_sets[k + 1])
            else:
                next_dt, next_d_ssim, next_d_ocr, next_d_layout, next_pres, next_loss = 0.0, 0.0, 0.0, 0.0, 0.0, 1.0

            # F2: Cumulative session memory (0..k-1)
            novel_toks = len(curr_toks - cum_tokens)
            novel_cells = len(curr_cells - cum_cells)
            max_prev_ocr_sim = max(
                (1.0 - compute_set_jaccard_dist(token_sets[p], curr_toks) for p in range(k)),
                default=0.0,
            )
            max_prev_ssim = float(np.max(sim_matrix[:k, k])) if k > 0 else 0.0

            cum_tokens |= curr_toks
            cum_cells |= curr_cells

            # F3: Forward erasure / redundancy check (k+1..m-1)
            if k + 1 < m:
                max_fwd_ocr = max(compute_ocr_containment(curr_toks, token_sets[q])[0] for q in range(k + 1, m))
                max_fwd_layout = max(compute_ocr_containment(curr_cells, cell_sets[q])[0] for q in range(k + 1, m))
                max_fwd_ssim = float(np.max(sim_matrix[k, k + 1 :]))
            else:
                max_fwd_ocr, max_fwd_layout, max_fwd_ssim = 0.0, 0.0, 0.0

            role = gt_map.get(fname, {}).get("role_type", "state") if gt_map is not None else "unknown"
            final_label = 1 if role == "final" else 0

            rows.append({
                "session_id": f["session_id"],
                "domain_type": domain_type,
                "frame_id": f["frame_id"],
                "frame_filename": fname,
                "timestamp_sec": float(f["timestamp_sec"]),
                "chronological_idx": int(f["chronological_idx"]),
                "state_idx": k,
                "final_frame": final_label,
                # F0
                "num_tokens": float(num_toks),
                "unique_tokens": float(uniq_toks),
                "num_boxes": float(f.get("num_boxes", 0)),
                "mean_conf": float(f.get("mean_conf", 0.0)),
                "spatial_cells_count": float(cells_cnt),
                "spatial_coverage_frac": float(cells_cnt / 256.0),
                "edge_density": float(f.get("edge_density", 0.0)),
                "foreground_ink_ratio": float(f.get("foreground_ink_ratio", 0.0)),
                "log_laplacian_var": float(np.log1p(max(0.0, float(f.get("laplacian_var", 0.0))))),
                # F1
                "is_first_state": 1.0 if k == 0 else 0.0,
                "is_last_state": 1.0 if k == m - 1 else 0.0,
                "state_dt_prev": prev_dt,
                "state_dt_next": next_dt,
                "prev_state_d_ssim": prev_d_ssim,
                "next_state_d_ssim": next_d_ssim,
                "prev_state_ocr_jaccard_dist": prev_d_ocr,
                "next_state_ocr_jaccard_dist": next_d_ocr,
                "prev_state_layout_iou_dist": prev_d_layout,
                "next_state_layout_iou_dist": next_d_layout,
                "prev_state_ocr_preservation": prev_pres,
                "prev_state_ocr_loss": prev_loss,
                "next_state_ocr_preservation": next_pres,
                "next_state_ocr_loss": next_loss,
                # F2
                "novel_tokens_vs_session": float(novel_toks),
                "novel_token_ratio_vs_session": float(novel_toks / max(1, uniq_toks)) if uniq_toks > 0 else 0.0,
                "novel_cells_vs_session": float(novel_cells),
                "novel_cell_ratio_vs_session": float(novel_cells / max(1, cells_cnt)) if cells_cnt > 0 else 0.0,
                "max_prev_state_ocr_sim": float(max_prev_ocr_sim),
                "max_prev_state_ssim": max_prev_ssim,
                "tokens_vs_running_max": float(uniq_toks / max(1, running_max_tokens)),
                "rel_state_pos": float(k / max(1, m - 1)),
                # F3
                "max_fwd_ocr_containment": float(max_fwd_ocr),
                "max_fwd_layout_containment": float(max_fwd_layout),
                "max_fwd_ssim": max_fwd_ssim,
                "frames_remaining_in_states": float(m - 1 - k),
            })

        return pd.DataFrame(rows)

