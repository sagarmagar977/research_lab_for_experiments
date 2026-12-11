"""
Experimental Feature Family E2: High-Resolution (320x180) Visual, Region-Level (8x8),
Illumination-Normalized, Scroll, and Ink Addition/Erasure Features.

Reads `sessions/<session>/candidate_frames/*.jpg` read-only and stores its cache strictly under
`experiments/fe_e1_e4/cache/highres_320x180/`. Never modifies production caches or folders.
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from experiments.fe_e1_e4.config import CACHE_DIR, ROOT

HR_W = 320
HR_H = 180
GRID_R = 8
GRID_C = 8


def _illum_normalize(gray: np.ndarray) -> np.ndarray:
    """Illumination normalization via zero-mean / unit-std linear stretch clipped to [0, 255]."""
    g = gray.astype(np.float32)
    mu = float(g.mean())
    sd = float(g.std())
    if sd < 1e-3:
        return gray
    norm = (g - mu) / sd
    norm = np.clip((norm * 45.0) + 128.0, 0.0, 255.0)
    return norm.astype(np.uint8)


def _compute_ink_mask(gray: np.ndarray) -> np.ndarray:
    """Binary foreground ink mask relative to median canvas background."""
    bg = float(np.median(gray))
    return (np.abs(gray.astype(np.float32) - bg) > 25.0).astype(np.uint8)


def build_or_load_highres_cache(session_id: str, filenames: List[str]) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Build or load 320x180 grayscale, illum-normalized, edge, and ink arrays for a session."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{session_id}.npz"
    t0 = time.time()

    if cache_path.is_file():
        npz = np.load(cache_path, allow_pickle=False)
        cached_names = npz["filenames"].tolist()
        if cached_names == filenames:
            bundle = {
                "gray": npz["gray"],
                "norm": npz["norm"],
                "edge": npz["edge"],
                "ink": npz["ink"],
            }
            mem_mb = sum(a.nbytes for a in bundle.values()) / (1024 * 1024)
            return bundle, {"session_id": session_id, "cache_hit": True, "build_sec": time.time() - t0, "mem_mb": round(mem_mb, 2)}

    cand_dir = ROOT / "sessions" / session_id / "candidate_frames"
    grays, norms, edges, inks = [], [], [], []
    for fn in filenames:
        img = cv2.imread(str(cand_dir / fn), cv2.IMREAD_GRAYSCALE)
        if img is None:
            g = np.zeros((HR_H, HR_W), dtype=np.uint8)
        else:
            g = cv2.resize(img, (HR_W, HR_H), interpolation=cv2.INTER_AREA)
        grays.append(g)
        norms.append(_illum_normalize(g))
        edges.append(cv2.Canny(g, 80, 160))
        inks.append(_compute_ink_mask(g))

    arr_gray = np.stack(grays, axis=0)
    arr_norm = np.stack(norms, axis=0)
    arr_edge = np.stack(edges, axis=0)
    arr_ink = np.stack(inks, axis=0)

    np.savez_compressed(
        cache_path,
        filenames=np.array(filenames),
        gray=arr_gray,
        norm=arr_norm,
        edge=arr_edge,
        ink=arr_ink,
    )
    bundle = {"gray": arr_gray, "norm": arr_norm, "edge": arr_edge, "ink": arr_ink}
    mem_mb = sum(a.nbytes for a in bundle.values()) / (1024 * 1024)
    return bundle, {"session_id": session_id, "cache_hit": False, "build_sec": round(time.time() - t0, 3), "mem_mb": round(mem_mb, 2)}


def _grid_8x8_mad_stats(img_a: np.ndarray, img_b: np.ndarray, active_thresh: float = 0.03) -> Tuple[float, float, float]:
    """Compute per-cell MAD over an 8x8 grid on 320x180 frames -> (max, p95, active_frac)."""
    diff = np.abs(img_a.astype(np.float32) - img_b.astype(np.float32)) / 255.0
    # Crop height 180 -> 176 (divisible by 8: 22 px/row), width 320 (40 px/col)
    diff_c = diff[:176, :320].reshape(GRID_R, 22, GRID_C, 40)
    cell_means = diff_c.mean(axis=(1, 3)).ravel()
    return (
        float(cell_means.max()),
        float(np.percentile(cell_means, 95)),
        float((cell_means > active_thresh).mean()),
    )


def _vertical_scroll_shift(edge_a: np.ndarray, edge_b: np.ndarray, max_lag: int = 24) -> float:
    """Estimate normalized vertical scroll shift via 1D row-projection cross-correlation."""
    pa = edge_a.mean(axis=1).astype(np.float32)
    pb = edge_b.mean(axis=1).astype(np.float32)
    pa -= pa.mean()
    pb -= pb.mean()
    denom = float(np.linalg.norm(pa) * np.linalg.norm(pb))
    if denom < 1e-6:
        return 0.0
    best_lag, best_corr = 0, -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            c = float(np.dot(pa, pb) / denom)
        elif lag > 0:
            c = float(np.dot(pa[:-lag], pb[lag:]) / denom)
        else:
            c = float(np.dot(pa[-lag:], pb[:lag]) / denom)
        if c > best_corr:
            best_corr = c
            best_lag = lag
    return float(abs(best_lag) / max_lag)


def _ink_added_erased(ink_a: np.ndarray, ink_b: np.ndarray) -> Tuple[float, float]:
    """Return (ink_added_ratio, ink_erased_ratio) from frame a -> b."""
    a_bool = ink_a > 0
    b_bool = ink_b > 0
    added = float(np.logical_and(b_bool, ~a_bool).sum()) / max(1.0, float(b_bool.sum()))
    erased = float(np.logical_and(a_bool, ~b_bool).sum()) / max(1.0, float(a_bool.sum()))
    return added, erased


def extract_e2_l2_features(df_l2: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]], List[Dict]]:
    """Extract E2 320x180 whole-frame, region-level, and ink dynamics features for L2."""
    rows = []
    perf_logs = []

    for sid, grp in df_l2.groupby("session_id", sort=False):
        fnames = grp["frame_filename"].tolist()
        bundle, stats = build_or_load_highres_cache(sid, fnames)
        t_feat = time.time()

        gray = bundle["gray"]
        norm = bundle["norm"]
        edge = bundle["edge"]
        ink = bundle["ink"]
        n = len(fnames)

        # Precompute adjacent transitions i-1 -> i
        d_ssim = np.zeros(n, dtype=np.float32)
        mad_raw = np.zeros(n, dtype=np.float32)
        mad_norm = np.zeros(n, dtype=np.float32)
        edge_chg = np.zeros(n, dtype=np.float32)
        g_max = np.zeros(n, dtype=np.float32)
        g_p95 = np.zeros(n, dtype=np.float32)
        g_act = np.zeros(n, dtype=np.float32)
        scroll = np.zeros(n, dtype=np.float32)
        ink_add = np.zeros(n, dtype=np.float32)
        ink_era = np.zeros(n, dtype=np.float32)

        for i in range(1, n):
            d_ssim[i] = float(np.clip(1.0 - structural_similarity(gray[i - 1], gray[i], data_range=255), 0.0, 1.0))
            mad_raw[i] = float(np.mean(np.abs(gray[i - 1].astype(np.float32) - gray[i].astype(np.float32))) / 255.0)
            mad_norm[i] = float(np.mean(np.abs(norm[i - 1].astype(np.float32) - norm[i].astype(np.float32))) / 255.0)
            edge_chg[i] = float(np.mean(np.abs(edge[i - 1].astype(np.float32) - edge[i].astype(np.float32))) / 255.0)
            g_max[i], g_p95[i], g_act[i] = _grid_8x8_mad_stats(norm[i - 1], norm[i])
            scroll[i] = _vertical_scroll_shift(edge[i - 1], edge[i])
            ink_add[i], ink_era[i] = _ink_added_erased(ink[i - 1], ink[i])

        for i in range(n):
            rows.append({
                "session_id": sid,
                "frame_filename": fnames[i],
                # E2a whole-frame 320x180
                "prev_d_ssim_320": float(d_ssim[i]) if i > 0 else 0.0,
                "next_d_ssim_320": float(d_ssim[i + 1]) if i + 1 < n else 0.0,
                "prev_mad_320": float(mad_raw[i]) if i > 0 else 0.0,
                "next_mad_320": float(mad_raw[i + 1]) if i + 1 < n else 0.0,
                "prev_mad_320_norm": float(mad_norm[i]) if i > 0 else 0.0,
                "next_mad_320_norm": float(mad_norm[i + 1]) if i + 1 < n else 0.0,
                "prev_edge_320": float(edge_chg[i]) if i > 0 else 0.0,
                "next_edge_320": float(edge_chg[i + 1]) if i + 1 < n else 0.0,
                # E2b region 8x8 + scroll
                "prev_grid_max_mad": float(g_max[i]) if i > 0 else 0.0,
                "prev_grid_p95_mad": float(g_p95[i]) if i > 0 else 0.0,
                "prev_grid_active_frac": float(g_act[i]) if i > 0 else 0.0,
                "next_grid_max_mad": float(g_max[i + 1]) if i + 1 < n else 0.0,
                "next_grid_p95_mad": float(g_p95[i + 1]) if i + 1 < n else 0.0,
                "next_grid_active_frac": float(g_act[i + 1]) if i + 1 < n else 0.0,
                "vertical_scroll_shift_next": float(scroll[i + 1]) if i + 1 < n else 0.0,
                # E2c ink addition/erasure
                "ink_added_prev": float(ink_add[i]) if i > 0 else 0.0,
                "ink_erased_prev": float(ink_era[i]) if i > 0 else 0.0,
                "ink_added_next": float(ink_add[i + 1]) if i + 1 < n else 0.0,
                "ink_erased_next": float(ink_era[i + 1]) if i + 1 < n else 0.0,
            })

        stats["l2_feat_sec"] = round(time.time() - t_feat, 3)
        stats["n_frames"] = n
        perf_logs.append(stats)

    subgroups = {
        "E2a_whole320": ["prev_d_ssim_320", "next_d_ssim_320", "prev_mad_320", "next_mad_320", "prev_mad_320_norm", "next_mad_320_norm", "prev_edge_320", "next_edge_320"],
        "E2b_region8x8": ["prev_grid_max_mad", "prev_grid_p95_mad", "prev_grid_active_frac", "next_grid_max_mad", "next_grid_p95_mad", "next_grid_active_frac", "vertical_scroll_shift_next"],
        "E2c_ink_dynamics": ["ink_added_prev", "ink_erased_prev", "ink_added_next", "ink_erased_next"],
    }
    subgroups["E2_full"] = sum(subgroups.values(), [])
    return pd.DataFrame(rows), subgroups, perf_logs


def extract_e2_l3_features(df_l3: pd.DataFrame, l2_all_fnames_by_sess: Dict[str, List[str]]) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Extract E2 320x180 region & ink containment features for L3 over any chronological state sequence."""
    rows = []
    for sid, grp in df_l3.groupby("session_id", sort=False):
        all_fns = l2_all_fnames_by_sess[sid]
        bundle, _ = build_or_load_highres_cache(sid, all_fns)
        fn_to_idx = {fn: i for i, fn in enumerate(all_fns)}

        state_fns = grp["frame_filename"].tolist()
        idxs = [fn_to_idx[fn] for fn in state_fns]
        norms = bundle["norm"][idxs]
        edges = bundle["edge"][idxs]
        inks = (bundle["ink"][idxs] > 0)
        m = len(state_fns)

        # Suffix union of ink masks for fast O(m) unrecovered novel ink score
        suffix_union = np.zeros_like(inks, dtype=bool)
        if m > 1:
            running = np.zeros_like(inks[0], dtype=bool)
            for k in range(m - 1, 0, -1):
                running = np.logical_or(running, inks[k])
                suffix_union[k - 1] = running

        for k in range(m):
            if k + 1 < m:
                g_max_n, g_p95_n, g_act_n = _grid_8x8_mad_stats(norms[k], norms[k + 1])
                scroll_n = _vertical_scroll_shift(edges[k], edges[k + 1])
                ink_add_n, ink_era_n = _ink_added_erased(inks[k].astype(np.uint8), inks[k + 1].astype(np.uint8))
                # Max forward pairwise ink containment
                k_sum = max(1.0, float(inks[k].sum()))
                max_fwd_ink = max(float(np.logical_and(inks[k], inks[q]).sum() / k_sum) for q in range(k + 1, m))
            else:
                g_max_n, g_p95_n, g_act_n, scroll_n, ink_add_n, ink_era_n, max_fwd_ink = 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0

            novel_ink = np.logical_and(inks[k], ~inks[k - 1]) if k > 0 else inks[k]
            novel_sum = float(novel_ink.sum())
            if novel_sum > 0:
                unrec_novel = float(np.logical_and(novel_ink, ~suffix_union[k]).sum() / novel_sum)
            else:
                unrec_novel = 0.0

            rows.append({
                "session_id": sid,
                "frame_filename": state_fns[k],
                "next_state_grid_max_mad": g_max_n,
                "next_state_grid_p95_mad": g_p95_n,
                "next_state_grid_active_frac": g_act_n,
                "next_state_scroll_shift": scroll_n,
                "ink_added_next_state": ink_add_n,
                "ink_erased_next_state": ink_era_n,
                "visual_containment_fwd_ink": float(max_fwd_ink),
                "unrecovered_novel_ink_score": float(unrec_novel),
            })

    subgroups = {
        "E2b_region8x8": ["next_state_grid_max_mad", "next_state_grid_p95_mad", "next_state_grid_active_frac", "next_state_scroll_shift"],
        "E2c_ink_dynamics": ["ink_added_next_state", "ink_erased_next_state", "visual_containment_fwd_ink", "unrecovered_novel_ink_score"],
    }
    subgroups["E2_full"] = sum(subgroups.values(), [])
    return pd.DataFrame(rows), subgroups

