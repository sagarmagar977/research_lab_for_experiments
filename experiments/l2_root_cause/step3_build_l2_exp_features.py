"""
Phase 3: Build Audit-Driven L2 Experimental Features (Read-Only on Caches & Datasets).

Outputs strictly inside `experiments/l2_root_cause/`:
- `phase3_l2_exp_features_4512.csv`
- `phase3_feature_manifest.json`
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(r"z:\reboot thesis\candidate frame selction lab")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.fe_e1_e4.features_e1_e3 import (
    E1_L2_EXACT_DUPS,
    E1_L2_HIGH_ETA_RAW,
    E1_L2_NORM_COLS,
    _count_text_lines,
    _detect_static_chrome_tokens,
    _load_session_ocr_meta,
    add_e1_session_norm_features,
)
from experiments.fe_e1_e4.features_e2_highres import (
    _grid_8x8_mad_stats,
    _ink_added_erased,
    _vertical_scroll_shift,
    build_or_load_highres_cache,
)
from modules.features.l2_extractor import L2_ALL_FEATURES
from modules.features.pairwise_utils import compute_set_jaccard_dist

OUT_DIR = ROOT / "experiments" / "l2_root_cause"

F1_TEMPORAL_SETTLING = [
    "fwd_RunStable_sec",
    "fwd_RunStable_count",
    "bwd_RunStable_sec",
    "time_since_major_change_sec",
    "settle_accel_norm320",
    "is_settled_plateau_end",
]

F2_CONTENT_ADDDEL_BROLL = [
    "active_tokens_count",
    "active_new_tokens",
    "active_lost_tokens_next",
    "new_token_persistence_3",
    "z_sess_active_tokens",
    "broll_wipe_score",
]

F3_CODING_ACTIVE_SETTLING = [
    "active_line_count",
    "delta_prev_lines",
    "abs_delta_next_lines",
    "line_count_stable_3",
    "active_token_persist_next",
    "scroll_shift_320",
]

F4_MATHSLIDE_REGION_320 = [
    "prev_grid8_max_320",
    "next_grid8_max_320",
    "next_grid8_active_frac_320",
    "ink_added_prev_320",
    "ink_erased_next_320",
    "new_ink_persistence_2",
]


def _bbox_center_cell(b: List[float], grid_n: int = 8) -> Tuple[int, int]:
    xc = 0.5 * (float(b[0]) + float(b[2]))
    yc = 0.5 * (float(b[1]) + float(b[3]))
    r = min(grid_n - 1, max(0, int(yc * grid_n)))
    c = min(grid_n - 1, max(0, int(xc * grid_n)))
    return (r, c)


def main() -> None:
    t0 = time.time()
    df_raw = pd.read_csv(ROOT / "datasets" / "L2" / "combined.csv")
    assert len(df_raw) == 4512, f"Expected 4512 rows, got {len(df_raw)}"
    df_raw["_orig_row_idx"] = np.arange(len(df_raw), dtype=np.int64)

    # Sort chronologically within each session while preserving original index
    df_sorted = df_raw.sort_values(["session_id", "chronological_idx"], kind="mergesort").reset_index(drop=True)

    # E1 unsupervised within-session normalization (10 columns)
    df_e1, e1_norm_cols = add_e1_session_norm_features(df_sorted, E1_L2_NORM_COLS, is_l3=False)
    assert len(e1_norm_cols) == 10, f"Expected 10 E1 norm cols, got {len(e1_norm_cols)}"

    feat_rows: List[Dict[str, float]] = []

    for sid, grp in df_e1.groupby("session_id", sort=False):
        n = len(grp)
        fnames = grp["frame_filename"].tolist()
        timestamps = grp["timestamp_sec"].to_numpy(dtype=np.float64)
        prev_d_ssim = grp["prev_d_ssim"].to_numpy(dtype=np.float64)
        prev_tok_add = grp["prev_tokens_added"].to_numpy(dtype=np.float64)
        next_tok_rem = grp["next_tokens_removed"].to_numpy(dtype=np.float64)
        orig_idxs = grp["_orig_row_idx"].to_numpy(dtype=np.int64)

        meta_map = _load_session_ocr_meta(sid)
        recs = [meta_map.get(fn, {}) for fn in fnames]
        static_toks = _detect_static_chrome_tokens(recs, freq_thresh=0.75)

        bundle, st_hr = build_or_load_highres_cache(sid, fnames)
        assert st_hr["cache_hit"], f"Highres cache miss for {sid}"
        norm = bundle["norm"]
        edge = bundle["edge"]
        ink = bundle["ink"]

        active_sets: List[Set[str]] = [set(r.get("tokens", [])) - static_toks for r in recs]

        # Static spatial cells from bbox centers (>= 80% frequency when >= 3 static cells)
        cell_counts: Counter = Counter()
        for r in recs:
            cells_i = {_bbox_center_cell(b) for b in r.get("bboxes", []) if len(b) == 4}
            for c in cells_i:
                cell_counts[c] += 1
        static_cells = {c for c, cnt in cell_counts.items() if cnt >= 0.80 * n}

        active_lines: List[int] = []
        for r in recs:
            bboxes = [b for b in r.get("bboxes", []) if len(b) == 4]
            if len(static_cells) >= 3:
                bboxes = [b for b in bboxes if _bbox_center_cell(b) not in static_cells]
            lc, _ = _count_text_lines(bboxes)
            active_lines.append(lc)

        # Precompute adjacent transitions k -> k+1
        step_mad = np.zeros(max(0, n - 1), dtype=np.float64)
        step_gmax = np.zeros(max(0, n - 1), dtype=np.float64)
        step_gp95 = np.zeros(max(0, n - 1), dtype=np.float64)
        step_gact = np.zeros(max(0, n - 1), dtype=np.float64)
        step_jac = np.zeros(max(0, n - 1), dtype=np.float64)
        step_ink_add = np.zeros(max(0, n - 1), dtype=np.float64)
        step_ink_era = np.zeros(max(0, n - 1), dtype=np.float64)
        step_scroll = np.zeros(max(0, n - 1), dtype=np.float64)

        for k in range(n - 1):
            step_mad[k] = float(np.mean(np.abs(norm[k + 1].astype(np.float32) - norm[k].astype(np.float32))) / 255.0)
            gmax, gp95, gact = _grid_8x8_mad_stats(norm[k], norm[k + 1], active_thresh=0.03)
            step_gmax[k] = gmax
            step_gp95[k] = gp95
            step_gact[k] = gact
            step_jac[k] = float(compute_set_jaccard_dist(active_sets[k], active_sets[k + 1]))
            ia, ie = _ink_added_erased(ink[k], ink[k + 1])
            step_ink_add[k] = ia
            step_ink_era[k] = ie
            step_scroll[k] = float(_vertical_scroll_shift(edge[k], edge[k + 1], max_lag=24))

        settled_step = (step_mad < 0.015) & (step_jac < 0.25)

        # Unsupervised within-session stats for F2
        act_counts = np.array([len(s) for s in active_sets], dtype=np.float64)
        act_mu = float(act_counts.mean())
        act_sd = float(act_counts.std())
        act_med = float(np.median(act_counts))
        pct_act = pd.Series(act_counts).rank(pct=True).to_numpy(dtype=np.float64)

        prev_mads = np.array([step_mad[i - 1] if i > 0 else 0.0 for i in range(n)], dtype=np.float64)
        next_mads = np.array([step_mad[i] if i < n - 1 else 0.0 for i in range(n)], dtype=np.float64)
        motion320 = prev_mads + next_mads
        pct_motion320 = pd.Series(motion320).rank(pct=True).to_numpy(dtype=np.float64)

        last_major_t = timestamps[0]

        for i in range(n):
            prev_mad = float(prev_mads[i])
            next_mad = float(next_mads[i])

            # F1: Temporal Settling
            if i > 0 and (step_gp95[i - 1] >= 0.04 or prev_d_ssim[i] >= 0.08):
                last_major_t = timestamps[i]
            time_since_major = float(max(0.0, timestamps[i] - last_major_t))

            fwd_cnt = 0
            k = i
            while k < n - 1 and settled_step[k]:
                fwd_cnt += 1
                k += 1
            fwd_sec = float(timestamps[i + fwd_cnt] - timestamps[i]) if fwd_cnt > 0 else 0.0

            bwd_cnt = 0
            k = i - 1
            while k >= 0 and settled_step[k]:
                bwd_cnt += 1
                k -= 1
            bwd_sec = float(timestamps[i] - timestamps[i - bwd_cnt]) if bwd_cnt > 0 else 0.0

            settle_accel = float((prev_mad - next_mad) / (prev_mad + next_mad + 1e-4))
            is_plateau_end = float(
                (prev_mad < 0.015 and next_mad >= 0.03)
                or (fwd_cnt == 0 and prev_tok_add[i] > 0.0 and next_tok_rem[i] > 0.0)
            )

            # F2: Content Addition/Deletion & B-roll/Wipe
            a_curr = active_sets[i]
            act_cnt = float(len(a_curr))
            act_new = len(a_curr - active_sets[i - 1]) if i > 0 else len(a_curr)
            act_lost_next = len(a_curr - active_sets[i + 1]) if i + 1 < n else 0

            new_set = (a_curr - active_sets[i - 1]) if i > 0 else a_curr
            if not new_set:
                new_set = a_curr
            if not new_set:
                new_tok_pers3 = 0.0
            elif i >= n - 1:
                new_tok_pers3 = 1.0
            else:
                fut_indices = [j for j in (i + 1, i + 2, i + 3) if j < n]
                req = min(2, len(fut_indices))
                kept = sum(1 for tok in new_set if sum(1 for j in fut_indices if tok in active_sets[j]) >= req)
                new_tok_pers3 = float(kept / len(new_set))

            z_sess_act = float((act_cnt - act_mu) / (act_sd + 1e-6))
            is_depleted = 1.0 if (act_cnt == 0.0 and act_med >= 3.0) else 0.0
            broll_score = float((1.0 - pct_act[i]) * pct_motion320[i] + is_depleted)

            # F3: Coding Active Settling
            lc = active_lines[i]
            d_prev_lines = float(lc - active_lines[i - 1]) if i > 0 else 0.0
            abs_d_next_lines = float(abs(active_lines[i + 1] - lc)) if i + 1 < n else 0.0
            if lc > 0:
                if i + 2 < n:
                    lc_stable3 = float(active_lines[i + 1] == lc and active_lines[i + 2] == lc)
                elif i + 1 < n:
                    lc_stable3 = float(active_lines[i + 1] == lc)
                else:
                    lc_stable3 = 1.0
            else:
                lc_stable3 = 0.0

            act_tok_pers_next = float(1.0 - step_jac[i]) if i + 1 < n else 1.0
            scroll_320 = float(max(step_scroll[i - 1] if i > 0 else 0.0, step_scroll[i] if i + 1 < n else 0.0))

            # F4: Math/Slide Region 320x180 & Ink
            prev_gmax = float(step_gmax[i - 1]) if i > 0 else 0.0
            next_gmax = float(step_gmax[i]) if i + 1 < n else 0.0
            next_gact = float(step_gact[i]) if i + 1 < n else 0.0
            ink_add_prev = float(step_ink_add[i - 1]) if i > 0 else 0.0
            ink_era_next = float(step_ink_era[i]) if i + 1 < n else 0.0

            if i == 0 or i >= n - 1:
                new_ink_pers2 = 1.0
            else:
                added_mask = (ink[i] > 0) & (ink[i - 1] == 0)
                n_added = int(added_mask.sum())
                if n_added < 8:
                    new_ink_pers2 = 1.0
                else:
                    new_ink_pers2 = float(((ink[i + 1] > 0) & added_mask).sum() / n_added)

            feat_rows.append(
                {
                    "_orig_row_idx": int(orig_idxs[i]),
                    "fwd_RunStable_sec": fwd_sec,
                    "fwd_RunStable_count": float(fwd_cnt),
                    "bwd_RunStable_sec": bwd_sec,
                    "time_since_major_change_sec": time_since_major,
                    "settle_accel_norm320": settle_accel,
                    "is_settled_plateau_end": is_plateau_end,
                    "active_tokens_count": act_cnt,
                    "active_new_tokens": float(act_new),
                    "active_lost_tokens_next": float(act_lost_next),
                    "new_token_persistence_3": new_tok_pers3,
                    "z_sess_active_tokens": z_sess_act,
                    "broll_wipe_score": broll_score,
                    "active_line_count": float(lc),
                    "delta_prev_lines": d_prev_lines,
                    "abs_delta_next_lines": abs_d_next_lines,
                    "line_count_stable_3": lc_stable3,
                    "active_token_persist_next": act_tok_pers_next,
                    "scroll_shift_320": scroll_320,
                    "prev_grid8_max_320": prev_gmax,
                    "next_grid8_max_320": next_gmax,
                    "next_grid8_active_frac_320": next_gact,
                    "ink_added_prev_320": ink_add_prev,
                    "ink_erased_next_320": ink_era_next,
                    "new_ink_persistence_2": new_ink_pers2,
                }
            )

    df_new = pd.DataFrame(feat_rows)
    df_merged = df_e1.merge(df_new, on="_orig_row_idx", how="inner")
    df_merged = df_merged.sort_values("_orig_row_idx", kind="mergesort").reset_index(drop=True)
    assert len(df_merged) == 4512
    assert (df_merged["_orig_row_idx"].to_numpy() == np.arange(4512)).all()

    new_24 = F1_TEMPORAL_SETTLING + F2_CONTENT_ADDDEL_BROLL + F3_CODING_ACTIVE_SETTLING + F4_MATHSLIDE_REGION_320
    all_check_cols = e1_norm_cols + new_24
    for c in all_check_cols:
        vals = df_merged[c].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all(), f"Non-finite values in {c}"

    out_df = df_merged.drop(columns=["_orig_row_idx"])
    out_csv = OUT_DIR / "phase3_l2_exp_features_4512.csv"
    out_df.to_csv(out_csv, index=False)

    b0_cols = [c for c in L2_ALL_FEATURES if c not in set(E1_L2_EXACT_DUPS + E1_L2_HIGH_ETA_RAW)] + e1_norm_cols
    manifest = {
        "n_rows": len(out_df),
        "e0_features_47": list(L2_ALL_FEATURES),
        "e1_removed": list(E1_L2_EXACT_DUPS + E1_L2_HIGH_ETA_RAW),
        "e1_norm_10": e1_norm_cols,
        "b0_clean_52": b0_cols,
        "F1_Temporal_Settling": F1_TEMPORAL_SETTLING,
        "F2_Content_AddDel_Broll": F2_CONTENT_ADDDEL_BROLL,
        "F3_Coding_Active_Settling": F3_CODING_ACTIVE_SETTLING,
        "F4_MathSlide_Region_320": F4_MATHSLIDE_REGION_320,
        "build_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "phase3_feature_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Step 3 complete: {len(out_df)} rows, {len(new_24)} new features + {len(e1_norm_cols)} E1 norm features in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()

