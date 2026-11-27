import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

import sys
ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
sys.path.insert(0, str(ROOT))

from modules.l2.keyframe_selector import get_spatial_cells_16x16

SESSIONS = [
    "slides_AA",
    "linear_algebra_session",
    "matrix-sesson",
    "MATH-SESSION",
    "math_test_frames",
    "CODING_SESSION",
    "coding_test_frames_l1_curated",
]

DOMAIN_MAP = {
    "slides_AA": "Slides",
    "linear_algebra_session": "LinAlg_Matrix",
    "matrix-sesson": "LinAlg_Matrix",
    "MATH-SESSION": "Math",
    "math_test_frames": "Math",
    "CODING_SESSION": "Coding",
    "coding_test_frames_l1_curated": "Coding",
}

CAUSAL_FEATURES = [
    # Frame-level instantaneous (t)
    "num_tokens",
    "unique_tokens",
    "token_dup_ratio",
    "num_boxes",
    "spatial_cells_count",
    "spatial_coverage_frac",
    "mean_conf",
    "min_conf",
    "std_conf",
    "has_ocr",
    "log_laplacian_var",
    # Causal session sharpness context (0..t)
    "lap_vs_causal_mean",
    "lap_causal_quantile",
    # Transition (t-1 -> t, strictly causal)
    "is_session_start",
    "prev_dt_sec",
    "log_prev_dt",
    "prev_d_ssim",
    "prev_d_ocr_jaccard",
    "prev_d_layout_iou",
    "prev_d_vit_cosine",
    "prev_ocr_preservation",
    "prev_ocr_loss",
    "prev_ocr_valid",
    "prev_layout_preservation",
    "prev_layout_loss",
    "prev_layout_valid",
    "prev_tokens_added",
    "prev_tokens_removed",
    "prev_tokens_net",
    "prev_cells_added",
    "prev_cells_removed",
    "ocr_jitter_prev_flag",
    # Causal intra-group running history (0..pos in A2 group)
    "is_group_start",
    "causal_pos_idx",
    "causal_elapsed_sec",
    "log_causal_elapsed",
    "cum_tokens_added",
    "cum_token_novelty_ratio",
    "cum_cells_added",
    "cum_cell_novelty_ratio",
    "tokens_vs_causal_group_max",
    "vit_dist_from_group_start",
    "vit_min_dist_prev_in_group",
    "trailing_5_mean_d_ssim",
    "z_prev_d_ssim",
    "z_prev_ocr_loss",
]

OFFLINE_ONLY_FEATURES = [
    # Next-frame lookahead (t -> t+1)
    "has_next_in_session",
    "has_next_in_group",
    "next_dt_sec",
    "log_next_dt",
    "dwell_ratio_next_vs_prev",
    "next_d_ssim",
    "next_d_ocr_jaccard",
    "next_d_layout_iou",
    "next_d_vit_cosine",
    "next_ocr_preservation",
    "next_ocr_loss",
    "next_ocr_valid",
    "next_tokens_added",
    "next_tokens_removed",
    # Group-complete lookahead (0..L-1)
    "is_last_in_group",
    "rel_pos_in_group",
    "frames_remaining_in_group",
    "group_len_offline",
    "tokens_vs_group_max_offline",
    "cells_vs_group_max_offline",
    "max_fwd_ocr_pres_in_group",
    "mean_fwd_ocr_pres_in_group",
    "ocr_loss_to_group_last",
    "vit_sim_to_last_in_group",
    "vit_min_dist_fwd_in_group",
    "quality_score_cached",
]

OFFLINE_FEATURES = CAUSAL_FEATURES + OFFLINE_ONLY_FEATURES


def _safe_float(v, default=0.0):
    if v is None:
        return default
    try:
        fv = float(v)
        if np.isnan(fv) or np.isinf(fv):
            return default
        return fv
    except Exception:
        return default


def _vit_cos_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    if v1 is None or v2 is None:
        return 0.0
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return float(np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0))


def build_dataset() -> Tuple[pd.DataFrame, np.ndarray]:
    rows: List[Dict] = []
    vit_list: List[np.ndarray] = []

    for s in SESSIONS:
        l2 = ROOT / "sessions" / s / "level2"
        fc = json.loads((l2 / "features_cache.json").read_text(encoding="utf-8"))
        gr = json.loads((l2 / "grouping_runs.json").read_text(encoding="utf-8"))
        qc = json.loads((l2 / "quality_cache.json").read_text(encoding="utf-8"))
        vit_npz = dict(np.load(l2 / "vit_embeddings.npz"))
        gt_df = pd.read_csv(l2 / "l2_2_ground_truth.csv")
        role_col = "role_type" if "role_type" in gt_df.columns else "role"

        gt_role_map = {str(r["frame_filename"]): str(r[role_col]) for _, r in gt_df.iterrows()}
        qc_frames = qc.get("frames", qc)

        fc_frames = sorted(fc["frames"], key=lambda x: int(x["candidate_seq_idx"]))
        fc_fn_order = [f["filename"] for f in fc_frames]
        fn_to_sess_idx = {fn: i for i, fn in enumerate(fc_fn_order)}

        trans_map = {(t["frame_a"], t["frame_b"]): t for t in fc["transitions"]}

        # Precompute strictly causal session-level Laplacian running stats in chronological order
        sess_lap_logs = {}
        sess_lap_causal_mean = {}
        sess_lap_causal_q = {}
        seen_laps = []
        for f in fc_frames:
            fn = f["filename"]
            lap = _safe_float(qc_frames.get(fn, {}).get("laplacian_variance"), 0.0)
            llap = float(np.log1p(max(0.0, lap)))
            seen_laps.append(llap)
            sess_lap_logs[fn] = llap
            sess_lap_causal_mean[fn] = llap - float(np.mean(seen_laps))
            if len(seen_laps) == 1:
                sess_lap_causal_q[fn] = 0.5
            else:
                rank = sum(1 for x in seen_laps if x <= llap)
                sess_lap_causal_q[fn] = float(rank / len(seen_laps))

        # Precompute lowercased token sets & spatial cells per frame
        tok_sets = {}
        cell_sets = {}
        for f in fc_frames:
            fn = f["filename"]
            tok_sets[fn] = set(str(t).lower() for t in f.get("tokens", []))
            cell_sets[fn] = get_spatial_cells_16x16(f.get("bboxes", []))

        a2_groups = gr["approach_a2"]["groups"]

        for g in a2_groups:
            gid = int(g["group_id"])
            g_frames = sorted(g["frames"], key=lambda x: int(x["candidate_seq_idx"]))
            L = len(g_frames)
            g_start_sec = float(g_frames[0]["timestamp_sec"])
            g_max_uniq = max(max(1, len(tok_sets[gf["filename"]])) for gf in g_frames)
            g_max_cells = max(max(1, len(cell_sets[gf["filename"]])) for gf in g_frames)
            last_fn = g_frames[-1]["filename"]
            last_toks = tok_sets[last_fn]
            last_vit = vit_npz[last_fn]
            first_vit = vit_npz[g_frames[0]["filename"]]

            cum_toks = set()
            cum_cells = set()
            causal_max_uniq = 0
            trailing_d = []
            trailing_ol = []
            seen_vits = []

            for pos, gf in enumerate(g_frames):
                fn = gf["filename"]
                s_idx = fn_to_sess_idx[fn]
                curr_toks = tok_sets[fn]
                curr_cells = cell_sets[fn]
                curr_vit = vit_npz[fn]
                confs = [float(c) for c in gf.get("confidences", [])]
                n_tok = int(gf.get("num_tokens", len(gf.get("tokens", []))))
                n_uniq = len(curr_toks)
                n_cells = len(curr_cells)
                causal_max_uniq = max(causal_max_uniq, n_uniq)

                # Labels
                role = gt_role_map.get(fn, "none")
                y_bin = 1 if role in ("state", "final") else 0
                y_3cls = 2 if role == "final" else (1 if role == "state" else 0)

                # Preceding transition (t-1 -> t in session)
                if s_idx == 0:
                    is_sess_start = 1.0
                    prev_tr = {}
                    prev_fn = None
                    prev_toks = set()
                    prev_cells = set()
                else:
                    is_sess_start = 0.0
                    prev_fn = fc_fn_order[s_idx - 1]
                    prev_tr = trans_map.get((prev_fn, fn), {})
                    prev_toks = tok_sets[prev_fn]
                    prev_cells = cell_sets[prev_fn]

                prev_dt = _safe_float(prev_tr.get("delta_time_sec"), 0.0)
                prev_d_ssim = _safe_float(prev_tr.get("d_ssim"), 0.0)
                prev_d_ocr = _safe_float(prev_tr.get("d_ocr_jaccard"), 0.0)
                prev_d_lay = _safe_float(prev_tr.get("d_layout_iou"), 0.0)
                prev_d_vit = _safe_float(prev_tr.get("d_vit_cosine"), 0.0)
                prev_ocr_valid = 1.0 if (not is_sess_start and bool(prev_tr.get("ocr_valid_raw", False)) and prev_tr.get("ocr_preservation") is not None) else 0.0
                prev_ocr_pres = _safe_float(prev_tr.get("ocr_preservation"), 0.0) if prev_ocr_valid else 0.0
                prev_ocr_loss = _safe_float(prev_tr.get("ocr_loss"), 0.0) if prev_ocr_valid else 0.0
                prev_lay_valid = 1.0 if (not is_sess_start and bool(prev_tr.get("layout_valid", False))) else 0.0
                prev_lay_pres = _safe_float(prev_tr.get("layout_preservation"), 0.0) if prev_lay_valid else 0.0
                prev_lay_loss = _safe_float(prev_tr.get("layout_loss"), 0.0) if prev_lay_valid else 0.0

                if is_sess_start:
                    prev_t_add = float(n_uniq)
                    prev_t_rem = 0.0
                    prev_t_net = float(n_uniq)
                    prev_c_add = float(n_cells)
                    prev_c_rem = 0.0
                else:
                    prev_t_add = float(len(curr_toks - prev_toks))
                    prev_t_rem = float(len(prev_toks - curr_toks))
                    prev_t_net = float(n_uniq - len(prev_toks))
                    prev_c_add = float(len(curr_cells - prev_cells))
                    prev_c_rem = float(len(prev_cells - curr_cells))

                ocr_jitter_flag = 1.0 if (not is_sess_start and prev_d_ssim < 0.01 and prev_ocr_loss >= 0.20 and prev_ocr_valid == 1.0) else 0.0

                # Causal group stats
                cum_t_add = float(len(curr_toks - cum_toks))
                cum_c_add = float(len(curr_cells - cum_cells))
                elapsed = max(0.0, float(gf["timestamp_sec"]) - g_start_sec)

                vit_start_dist = 1.0 - _vit_cos_sim(curr_vit, first_vit)
                if seen_vits:
                    vit_min_prev = min(1.0 - _vit_cos_sim(curr_vit, sv) for sv in seen_vits)
                else:
                    vit_min_prev = 1.0

                mean_5_d = float(np.mean(trailing_d[-5:])) if trailing_d else 0.0
                std_5_d = float(np.std(trailing_d[-5:])) if trailing_d else 0.0
                mean_5_o = float(np.mean(trailing_ol[-5:])) if trailing_ol else 0.0
                std_5_o = float(np.std(trailing_ol[-5:])) if trailing_ol else 0.0
                z_d = (prev_d_ssim - mean_5_d) / std_5_d if std_5_d > 1e-6 else 0.0
                z_o = (prev_ocr_loss - mean_5_o) / std_5_o if std_5_o > 1e-6 else 0.0

                # OFFLINE-ONLY Next transition & group future stats
                has_next_sess = 1.0 if s_idx < len(fc_fn_order) - 1 else 0.0
                has_next_grp = 1.0 if pos < L - 1 else 0.0
                if has_next_sess:
                    next_fn = fc_fn_order[s_idx + 1]
                    next_tr = trans_map.get((fn, next_fn), {})
                    next_toks = tok_sets[next_fn]
                    next_dt = _safe_float(next_tr.get("delta_time_sec"), 0.0)
                    next_d_ssim = _safe_float(next_tr.get("d_ssim"), 0.0)
                    next_d_ocr = _safe_float(next_tr.get("d_ocr_jaccard"), 0.0)
                    next_d_lay = _safe_float(next_tr.get("d_layout_iou"), 0.0)
                    next_d_vit = _safe_float(next_tr.get("d_vit_cosine"), 0.0)
                    next_ocr_valid = 1.0 if (bool(next_tr.get("ocr_valid_raw", False)) and next_tr.get("ocr_preservation") is not None) else 0.0
                    next_ocr_pres = _safe_float(next_tr.get("ocr_preservation"), 0.0) if next_ocr_valid else 0.0
                    next_ocr_loss = _safe_float(next_tr.get("ocr_loss"), 0.0) if next_ocr_valid else 0.0
                    next_t_add = float(len(next_toks - curr_toks))
                    next_t_rem = float(len(curr_toks - next_toks))
                else:
                    next_dt = 0.0
                    next_d_ssim = 0.0
                    next_d_ocr = 0.0
                    next_d_lay = 0.0
                    next_d_vit = 0.0
                    next_ocr_valid = 0.0
                    next_ocr_pres = 0.0
                    next_ocr_loss = 0.0
                    next_t_add = 0.0
                    next_t_rem = 0.0

                if pos < L - 1:
                    fwd_pres_list = []
                    fwd_vit_dists = []
                    for j in range(pos + 1, L):
                        fn_j = g_frames[j]["filename"]
                        t_j = tok_sets[fn_j]
                        if n_uniq > 0:
                            fwd_pres_list.append(len(curr_toks & t_j) / n_uniq)
                        else:
                            fwd_pres_list.append(1.0 if len(t_j) == 0 else 0.0)
                        fwd_vit_dists.append(1.0 - _vit_cos_sim(curr_vit, vit_npz[fn_j]))
                    max_fwd_pres = float(max(fwd_pres_list))
                    mean_fwd_pres = float(np.mean(fwd_pres_list))
                    vit_min_fwd = float(min(fwd_vit_dists))
                else:
                    max_fwd_pres = 1.0
                    mean_fwd_pres = 1.0
                    vit_min_fwd = 0.0

                ocr_loss_to_last = float(len(curr_toks - last_toks) / n_uniq) if n_uniq > 0 else 0.0
                q_cached = _safe_float(qc_frames.get(fn, {}).get("quality_score"), 0.5)

                rec = {
                    # Identifiers & metadata (NEVER used as model inputs)
                    "uid": f"{s}/{fn}",
                    "session": s,
                    "domain": DOMAIN_MAP[s],
                    "group_id": gid,
                    "filename": fn,
                    "candidate_seq_idx": int(gf["candidate_seq_idx"]),
                    "timestamp_sec": float(gf["timestamp_sec"]),
                    "timestamp_str": str(gf["timestamp_str"]),
                    "pos_in_group": pos,
                    "group_len": L,
                    "role_type": role,
                    "y_bin": y_bin,
                    "y_3cls": y_3cls,
                    # --- CAUSAL FEATURES ---
                    "num_tokens": float(n_tok),
                    "unique_tokens": float(n_uniq),
                    "token_dup_ratio": float(1.0 - n_uniq / max(n_tok, 1)) if n_tok > 0 else 0.0,
                    "num_boxes": float(gf.get("num_boxes", len(gf.get("bboxes", [])))),
                    "spatial_cells_count": float(n_cells),
                    "spatial_coverage_frac": float(n_cells / 256.0),
                    "mean_conf": float(np.mean(confs)) if confs else 0.0,
                    "min_conf": float(np.min(confs)) if confs else 0.0,
                    "std_conf": float(np.std(confs)) if confs else 0.0,
                    "has_ocr": 1.0 if n_tok > 0 else 0.0,
                    "log_laplacian_var": sess_lap_logs[fn],
                    "lap_vs_causal_mean": sess_lap_causal_mean[fn],
                    "lap_causal_quantile": sess_lap_causal_q[fn],
                    "is_session_start": is_sess_start,
                    "prev_dt_sec": prev_dt,
                    "log_prev_dt": float(np.log1p(max(0.0, prev_dt))),
                    "prev_d_ssim": prev_d_ssim,
                    "prev_d_ocr_jaccard": prev_d_ocr,
                    "prev_d_layout_iou": prev_d_lay,
                    "prev_d_vit_cosine": prev_d_vit,
                    "prev_ocr_preservation": prev_ocr_pres,
                    "prev_ocr_loss": prev_ocr_loss,
                    "prev_ocr_valid": prev_ocr_valid,
                    "prev_layout_preservation": prev_lay_pres,
                    "prev_layout_loss": prev_lay_loss,
                    "prev_layout_valid": prev_lay_valid,
                    "prev_tokens_added": prev_t_add,
                    "prev_tokens_removed": prev_t_rem,
                    "prev_tokens_net": prev_t_net,
                    "prev_cells_added": prev_c_add,
                    "prev_cells_removed": prev_c_rem,
                    "ocr_jitter_prev_flag": ocr_jitter_flag,
                    "is_group_start": 1.0 if pos == 0 else 0.0,
                    "causal_pos_idx": float(pos),
                    "causal_elapsed_sec": elapsed,
                    "log_causal_elapsed": float(np.log1p(elapsed)),
                    "cum_tokens_added": cum_t_add,
                    "cum_token_novelty_ratio": float(cum_t_add / n_uniq) if n_uniq > 0 else 0.0,
                    "cum_cells_added": cum_c_add,
                    "cum_cell_novelty_ratio": float(cum_c_add / n_cells) if n_cells > 0 else 0.0,
                    "tokens_vs_causal_group_max": float(n_uniq / max(1, causal_max_uniq)),
                    "vit_dist_from_group_start": vit_start_dist,
                    "vit_min_dist_prev_in_group": vit_min_prev,
                    "trailing_5_mean_d_ssim": mean_5_d,
                    "z_prev_d_ssim": float(np.clip(z_d, -10.0, 10.0)),
                    "z_prev_ocr_loss": float(np.clip(z_o, -10.0, 10.0)),
                    # --- OFFLINE-ONLY FEATURES ---
                    "has_next_in_session": has_next_sess,
                    "has_next_in_group": has_next_grp,
                    "next_dt_sec": next_dt,
                    "log_next_dt": float(np.log1p(max(0.0, next_dt))),
                    "dwell_ratio_next_vs_prev": float(np.log1p(max(0.0, next_dt)) - np.log1p(max(0.0, prev_dt))),
                    "next_d_ssim": next_d_ssim,
                    "next_d_ocr_jaccard": next_d_ocr,
                    "next_d_layout_iou": next_d_lay,
                    "next_d_vit_cosine": next_d_vit,
                    "next_ocr_preservation": next_ocr_pres,
                    "next_ocr_loss": next_ocr_loss,
                    "next_ocr_valid": next_ocr_valid,
                    "next_tokens_added": next_t_add,
                    "next_tokens_removed": next_t_rem,
                    "is_last_in_group": 1.0 if pos == L - 1 else 0.0,
                    "rel_pos_in_group": float(pos / max(L - 1, 1)),
                    "frames_remaining_in_group": float(L - 1 - pos),
                    "group_len_offline": float(L),
                    "tokens_vs_group_max_offline": float(n_uniq / g_max_uniq),
                    "cells_vs_group_max_offline": float(n_cells / g_max_cells),
                    "max_fwd_ocr_pres_in_group": max_fwd_pres,
                    "mean_fwd_ocr_pres_in_group": mean_fwd_pres,
                    "ocr_loss_to_group_last": ocr_loss_to_last,
                    "vit_sim_to_last_in_group": _vit_cos_sim(curr_vit, last_vit),
                    "vit_min_dist_fwd_in_group": vit_min_fwd,
                    "quality_score_cached": q_cached,
                }
                rows.append(rec)
                vit_list.append(curr_vit.astype(np.float32))

                cum_toks.update(curr_toks)
                cum_cells.update(curr_cells)
                seen_vits.append(curr_vit)
                trailing_d.append(prev_d_ssim)
                trailing_ol.append(prev_ocr_loss)

    df = pd.DataFrame(rows)
    vit_mat = np.vstack(vit_list)
    return df, vit_mat


def main():
    out_dir = ROOT / "scratch" / "l2_supervised_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    df, vit_mat = build_dataset()

    # Strict validation assertions
    assert len(df) == 1264, f"Expected 1264 rows, got {len(df)}"
    assert df["y_bin"].sum() == 126, f"Expected 126 GT frames, got {df['y_bin'].sum()}"
    assert (df["y_3cls"] == 1).sum() == 56
    assert (df["y_3cls"] == 2).sum() == 70
    assert df.groupby(["session", "group_id"]).ngroups == 62
    feat_cols = OFFLINE_FEATURES
    nan_cnt = int(df[feat_cols].isna().sum().sum())
    inf_cnt = int(np.isinf(df[feat_cols].values).sum())
    assert nan_cnt == 0 and inf_cnt == 0, f"Found nan={nan_cnt}, inf={inf_cnt}"

    df.to_parquet(out_dir / "pilot_dataset.parquet", index=False) if False else df.to_csv(out_dir / "pilot_dataset.csv", index=False)
    np.save(out_dir / "pilot_vit.npy", vit_mat)
    meta = {
        "n_rows": len(df),
        "n_groups": int(df.groupby(["session", "group_id"]).ngroups),
        "n_pos": int(df["y_bin"].sum()),
        "n_state": int((df["y_3cls"] == 1).sum()),
        "n_final": int((df["y_3cls"] == 2).sum()),
        "n_causal_features": len(CAUSAL_FEATURES),
        "n_offline_only_features": len(OFFLINE_ONLY_FEATURES),
        "n_offline_total_features": len(OFFLINE_FEATURES),
        "causal_features": CAUSAL_FEATURES,
        "offline_only_features": OFFLINE_ONLY_FEATURES,
        "vit_shape": list(vit_mat.shape),
    }
    (out_dir / "feature_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built pilot_dataset.csv: rows={len(df)}, causal={len(CAUSAL_FEATURES)}, offline={len(OFFLINE_FEATURES)}, vit={vit_mat.shape}, nan={nan_cnt}, inf={inf_cnt}")


if __name__ == "__main__":
    main()

