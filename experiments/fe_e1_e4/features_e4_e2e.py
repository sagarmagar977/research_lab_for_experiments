"""
Experimental Feature Family E4: Windowed Temporal Comparisons for E2E-Robust L3
and Strict Cross-Fitted L2 -> L3 Training/Evaluation Pipeline.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from experiments.fe_e1_e4.features_e1_e3 import _load_session_ocr_meta
from experiments.fe_e1_e4.features_e2_highres import _ink_added_erased, build_or_load_highres_cache
from modules.features.frame_cache import build_or_load_session_frame_cache
from modules.features.pairwise_utils import compute_ocr_containment, compute_thumb_ssim_dist

E4_WINDOW_FEATURES = [
    "win5s_ocr_loss",
    "win5s_d_ssim",
    "win10s_ocr_loss",
    "win5s_ink_erased",
]


def extract_e4_windowed_l3_features(
    df_l3: pd.DataFrame,
    l2_all_fnames_by_sess: Dict[str, List[str]],
    sessions_root: str,
) -> pd.DataFrame:
    """
    Compute Δt-windowed forward comparisons (Δt >= 5s and Δt >= 10s) over a chronological
    L2 state sequence so L3 is robust to clustered adjacent L2 false positives.
    """
    rows = []
    for sid, grp in df_l3.groupby("session_id", sort=False):
        meta_map = _load_session_ocr_meta(sid)
        cache_64 = build_or_load_session_frame_cache(f"{sessions_root}/{sid}", session_id=sid)
        fn_to_64 = {f["frame_filename"]: i for i, f in enumerate(cache_64["frames"])}
        thumbs_64 = cache_64["thumbs_gray"]

        all_fns = l2_all_fnames_by_sess[sid]
        hr_bundle, _ = build_or_load_highres_cache(sid, all_fns)
        fn_to_hr = {fn: i for i, fn in enumerate(all_fns)}
        hr_inks = hr_bundle["ink"]

        state_fns = grp["frame_filename"].tolist()
        ts = grp["timestamp_sec"].values.astype(float)
        tok_sets = [set(meta_map.get(fn, {}).get("tokens", [])) for fn in state_fns]
        m = len(state_fns)

        for k in range(m):
            # First future state at least 5s later (or last state)
            q5 = None
            q10 = None
            for q in range(k + 1, m):
                dt = ts[q] - ts[k]
                if q5 is None and dt >= 5.0:
                    q5 = q
                if q10 is None and dt >= 10.0:
                    q10 = q
                    break
            if k == m - 1:
                w5_ocr, w5_ssim, w10_ocr, w5_ink = 1.0, 1.0, 1.0, 1.0
            else:
                idx5 = q5 if q5 is not None else (m - 1)
                idx10 = q10 if q10 is not None else (m - 1)
                _, w5_ocr = compute_ocr_containment(tok_sets[k], tok_sets[idx5])
                _, w10_ocr = compute_ocr_containment(tok_sets[k], tok_sets[idx10])
                w5_ssim = compute_thumb_ssim_dist(
                    thumbs_64[fn_to_64[state_fns[k]]],
                    thumbs_64[fn_to_64[state_fns[idx5]]],
                )
                _, w5_ink = _ink_added_erased(
                    hr_inks[fn_to_hr[state_fns[k]]],
                    hr_inks[fn_to_hr[state_fns[idx5]]],
                )

            rows.append({
                "session_id": sid,
                "frame_filename": state_fns[k],
                "win5s_ocr_loss": float(w5_ocr),
                "win5s_d_ssim": float(w5_ssim),
                "win10s_ocr_loss": float(w10_ocr),
                "win5s_ink_erased": float(w5_ink),
            })

    return pd.DataFrame(rows)

