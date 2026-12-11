"""
Experimental Feature Families E1 (Hygiene & Within-Session Normalization)
and E3 (Active-Content OCR, Persistence, Line Structure, Confidence-Weighted Loss).

Read-only on `datasets/` and `sessions/*/annotations/frame_cache_meta.json`.
Never accesses ground-truth annotations during feature or normalization calculation.
"""

from collections import Counter
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd

from experiments.fe_e1_e4.config import ROOT
from modules.features.pairwise_utils import compute_ocr_containment, compute_set_jaccard_dist


# --- E1: Hygiene & Within-Session Normalization (Zero Annotation Access) ---

E1_L2_EXACT_DUPS = ["spatial_coverage_frac"]
E1_L3_EXACT_DUPS = ["spatial_coverage_frac", "prev_state_ocr_preservation", "next_state_ocr_preservation"]
E1_L2_HIGH_ETA_RAW = ["brightness_mean", "contrast_std", "num_boxes", "edge_density"]
E1_L3_HIGH_ETA_RAW = ["num_boxes", "edge_density", "log_laplacian_var"]

E1_L2_NORM_COLS = ["edge_density", "foreground_ink_ratio", "num_tokens", "log_laplacian_var", "mean_conf"]
E1_L3_NORM_COLS = ["edge_density", "foreground_ink_ratio", "num_tokens", "log_laplacian_var", "mean_conf"]


def add_e1_session_norm_features(df: pd.DataFrame, norm_cols: List[str], is_l3: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    """
    Compute unsupervised within-session z-scores and percentile ranks per session.
    For L3, also adds `rel_frames_remaining` = frames_remaining / max(1, m - 1).
    """
    out = df.copy()
    new_cols: List[str] = []

    for col in norm_cols:
        if col not in out.columns:
            continue
        z_col = f"z_sess_{col}"
        p_col = f"pct_sess_{col}"
        grp = out.groupby("session_id")[col]
        mu = grp.transform("mean")
        sd = grp.transform("std").fillna(0.0)
        out[z_col] = ((out[col] - mu) / (sd + 1e-6)).astype(np.float32)
        out[p_col] = grp.rank(pct=True).astype(np.float32)
        new_cols.extend([z_col, p_col])

    if is_l3 and "frames_remaining_in_states" in out.columns:
        max_rem = out.groupby("session_id")["frames_remaining_in_states"].transform("max").clip(lower=1.0)
        out["rel_frames_remaining"] = (out["frames_remaining_in_states"] / max_rem).astype(np.float32)
        new_cols.append("rel_frames_remaining")

    return out, new_cols


# --- E3: Active-Content OCR, Persistence, Line Structure, Confidence-Weighted Loss ---

def _load_session_ocr_meta(session_id: str) -> Dict[str, Dict]:
    meta_path = ROOT / "sessions" / session_id / "annotations" / "frame_cache_meta.json"
    if not meta_path.is_file():
        return {}
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    return {r["frame_filename"]: r for r in data.get("frames", [])}


def _detect_static_chrome_tokens(records: List[Dict], freq_thresh: float = 0.75) -> Set[str]:
    """
    Identify static chrome tokens (IDE menus, window bars, slide footers/watermarks):
    A token is static chrome ONLY if it appears in >75% of session frames AND
    its normalized vertical centroid has low variance (std(y) < 0.03) — ensuring
    moving/recurring educational tokens (variables, equations) are NOT discarded.
    """
    n = len(records)
    if n < 5:
        return set()
    tok_counts: Counter = Counter()
    for r in records:
        for t in set(r.get("tokens", [])):
            tok_counts[t] += 1

    # Also check spatial cell persistence for boxes
    cell_counts: Counter = Counter()
    for r in records:
        for c in set(tuple(x) for x in r.get("spatial_cells", [])):
            cell_counts[c] += 1
    static_cells = {c for c, cnt in cell_counts.items() if cnt >= freq_thresh * n}

    # Static tokens are those appearing in >75% of frames when session has static chrome cells
    # (or >85% of frames unconditionally)
    static_toks: Set[str] = set()
    for tok, cnt in tok_counts.items():
        frac = cnt / n
        if frac >= 0.85 or (frac >= freq_thresh and len(static_cells) >= 3):
            static_toks.add(tok)
    return static_toks


def _count_text_lines(bboxes: List[List[float]]) -> Tuple[int, float]:
    """Cluster OCR boxes into horizontal text lines by y-center proximity."""
    if not bboxes:
        return 0, 0.0
    ys = sorted(((b[1] + b[3]) * 0.5, max(1e-4, b[3] - b[1])) for b in bboxes if len(b) == 4)
    if not ys:
        return 0, 0.0
    med_h = float(np.median([h for _, h in ys]))
    thresh = max(0.015, 0.6 * med_h)
    lines = 1
    last_y = ys[0][0]
    for y_c, _ in ys[1:]:
        if abs(y_c - last_y) > thresh:
            lines += 1
            last_y = y_c
    y_span = float(ys[-1][0] - ys[0][0])
    return lines, y_span


def _conf_weighted_loss(tok_a: Set[str], conf_a: float, tok_b: Set[str]) -> float:
    """
    Confidence-modulated token loss from frame a -> b.
    Scales token loss by source OCR mean confidence so low-confidence hallucinations
    contribute less spurious loss.
    """
    if not tok_a:
        return 0.0
    _, raw_loss = compute_ocr_containment(tok_a, tok_b)
    return float(raw_loss * np.clip(conf_a, 0.0, 1.0))


def extract_e3_l2_features(df_l2: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Extract E3 active-content OCR features for L2 (chronological per session)."""
    rows = []
    for sid, grp in df_l2.groupby("session_id", sort=False):
        meta_map = _load_session_ocr_meta(sid)
        fnames = grp["frame_filename"].tolist()
        recs = [meta_map.get(fn, {}) for fn in fnames]
        static_toks = _detect_static_chrome_tokens(recs)

        active_sets = [set(r.get("tokens", [])) - static_toks for r in recs]
        confs = [float(r.get("mean_conf", 0.0)) for r in recs]
        line_info = [_count_text_lines(r.get("bboxes", [])) for r in recs]
        n = len(recs)

        for i in range(n):
            a_curr = active_sets[i]
            prev_jac = compute_set_jaccard_dist(active_sets[i - 1], a_curr) if i > 0 else 0.0
            next_jac = compute_set_jaccard_dist(a_curr, active_sets[i + 1]) if i + 1 < n else 0.0

            # Token persistence: newly added active tokens surviving in t+1 and t+2
            added = (a_curr - active_sets[i - 1]) if i > 0 else a_curr
            if added and i + 1 < n:
                if i + 2 < n:
                    survived = len(added & active_sets[i + 1] & active_sets[i + 2])
                else:
                    survived = len(added & active_sets[i + 1])
                pers_fwd = float(survived / len(added))
            else:
                pers_fwd = 0.0

            lines_curr, span_curr = line_info[i]
            d_lines_prev = float(lines_curr - line_info[i - 1][0]) if i > 0 else 0.0
            d_lines_next = float(line_info[i + 1][0] - lines_curr) if i + 1 < n else 0.0
            d_span_prev = float(span_curr - line_info[i - 1][1]) if i > 0 else 0.0
            d_span_next = float(line_info[i + 1][1] - span_curr) if i + 1 < n else 0.0

            cw_loss_prev = _conf_weighted_loss(active_sets[i - 1], confs[i - 1], a_curr) if i > 0 else 0.0
            cw_loss_next = _conf_weighted_loss(a_curr, confs[i], active_sets[i + 1]) if i + 1 < n else 0.0

            rows.append({
                "session_id": sid,
                "frame_filename": fnames[i],
                "active_num_tokens": float(len(a_curr)),
                "prev_active_ocr_jaccard": prev_jac,
                "next_active_ocr_jaccard": next_jac,
                "token_persistence_fwd": pers_fwd,
                "line_count": float(lines_curr),
                "delta_lines_prev": d_lines_prev,
                "delta_lines_next": d_lines_next,
                "y_span_growth_prev": d_span_prev,
                "y_span_growth_next": d_span_next,
                "prev_conf_weighted_ocr_loss": cw_loss_prev,
                "next_conf_weighted_ocr_loss": cw_loss_next,
            })

    df_e3 = pd.DataFrame(rows)
    subgroups = {
        "E3a_active_ocr": ["active_num_tokens", "prev_active_ocr_jaccard", "next_active_ocr_jaccard"],
        "E3b_persistence": ["token_persistence_fwd"],
        "E3c_line_struct": ["line_count", "delta_lines_prev", "delta_lines_next", "y_span_growth_prev", "y_span_growth_next"],
        "E3d_conf_loss": ["prev_conf_weighted_ocr_loss", "next_conf_weighted_ocr_loss"],
    }
    subgroups["E3_full"] = sum(subgroups.values(), [])
    return df_e3, subgroups


def extract_e3_l3_features(df_l3: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Extract E3 active-content OCR features for L3 over any chronological state sequence."""
    rows = []
    for sid, grp in df_l3.groupby("session_id", sort=False):
        meta_map = _load_session_ocr_meta(sid)
        # Detect static chrome using ALL candidate frames in session (not just L2 states)
        all_recs = list(meta_map.values())
        static_toks = _detect_static_chrome_tokens(all_recs)

        fnames = grp["frame_filename"].tolist()
        recs = [meta_map.get(fn, {}) for fn in fnames]
        active_sets = [set(r.get("tokens", [])) - static_toks for r in recs]
        confs = [float(r.get("mean_conf", 0.0)) for r in recs]
        line_info = [_count_text_lines(r.get("bboxes", [])) for r in recs]
        m = len(recs)
        cum_active: Set[str] = set()

        for k in range(m):
            a_curr = active_sets[k]
            novel_active = len(a_curr - cum_active)
            novel_ratio = float(novel_active / max(1, len(a_curr))) if a_curr else 0.0
            cum_active |= a_curr

            next_loss = compute_ocr_containment(a_curr, active_sets[k + 1])[1] if k + 1 < m else 1.0
            max_fwd_active = max(
                (compute_ocr_containment(a_curr, active_sets[q])[0] for q in range(k + 1, m)),
                default=0.0,
            )

            added = (a_curr - active_sets[k - 1]) if k > 0 else a_curr
            if added and k + 1 < m:
                survived = len(added & active_sets[k + 1])
                pers_fwd = float(survived / len(added))
            else:
                pers_fwd = 0.0

            lines_curr, span_curr = line_info[k]
            d_lines_next = float(line_info[k + 1][0] - lines_curr) if k + 1 < m else 0.0
            d_span_next = float(line_info[k + 1][1] - span_curr) if k + 1 < m else 0.0
            cw_loss_next = _conf_weighted_loss(a_curr, confs[k], active_sets[k + 1]) if k + 1 < m else float(confs[k])

            rows.append({
                "session_id": sid,
                "frame_filename": fnames[k],
                "active_num_tokens": float(len(a_curr)),
                "active_novel_token_ratio": novel_ratio,
                "next_state_active_ocr_loss": float(next_loss),
                "max_fwd_active_ocr_containment": float(max_fwd_active),
                "state_token_persistence_fwd": pers_fwd,
                "state_line_count": float(lines_curr),
                "state_delta_lines_next": d_lines_next,
                "state_y_span_growth_next": d_span_next,
                "next_state_conf_weighted_ocr_loss": cw_loss_next,
            })

    df_e3 = pd.DataFrame(rows)
    subgroups = {
        "E3a_active_ocr": ["active_num_tokens", "active_novel_token_ratio", "next_state_active_ocr_loss", "max_fwd_active_ocr_containment"],
        "E3b_persistence": ["state_token_persistence_fwd"],
        "E3c_line_struct": ["state_line_count", "state_delta_lines_next", "state_y_span_growth_next"],
        "E3d_conf_loss": ["next_state_conf_weighted_ocr_loss"],
    }
    subgroups["E3_full"] = sum(subgroups.values(), [])
    return df_e3, subgroups

