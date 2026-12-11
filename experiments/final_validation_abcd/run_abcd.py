"""
Final Controlled E2E Validation: Configurations A, B, C, D.

Strictly isolated under `experiments/final_validation_abcd/`.
Zero modifications to production code, models, datasets, annotations, or caches.
Reuses existing read-only caches (`sessions/*/annotations/frame_cache.*` and
`experiments/fe_e1_e4/cache/highres_320x180/*.npz`).

Configurations:
  A: E0 L2 + E0 GT-trained L3
  B: E0 L2 + E0 cross-fitted L3
  C: E0 L2 + full-feature cross-fitted L3
  D: E2 L2 + full-feature cross-fitted L3 (strictly trained on cross-fitted E2 L2 predictions)
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
sys.path.insert(0, str(ROOT))

from experiments.fe_e1_e4.config import (
    N_INNER_TH_SPLITS,
    RANDOM_SEED,
    THRESHOLD_GRID,
    get_outer_splits,
    make_experiment_models,
)
from experiments.fe_e1_e4.features_e1_e3 import (
    E1_L3_EXACT_DUPS,
    E1_L3_NORM_COLS,
    _detect_static_chrome_tokens,
    _load_session_ocr_meta,
    add_e1_session_norm_features,
)
from experiments.fe_e1_e4.features_e2_highres import (
    _grid_8x8_mad_stats,
    _ink_added_erased,
    build_or_load_highres_cache,
    extract_e2_l2_features,
)
from experiments.fe_e1_e4.features_e4_e2e import E4_WINDOW_FEATURES
from modules.features.frame_cache import build_or_load_session_frame_cache
from modules.features.l2_extractor import L2_ALL_FEATURES
from modules.features.l3_extractor import L3_ALL_FEATURES
from modules.features.pairwise_utils import compute_ocr_containment, compute_set_jaccard_dist


def _best_f2_th(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_s = 0.5, -1.0
    for th in THRESHOLD_GRID:
        s = fbeta_score(y_true, (y_prob >= th).astype(int), beta=2.0, zero_division=0)
        if s > best_s:
            best_s, best_th = s, float(th)
    return best_th


def _tune_th_inner_cv(base_clf, X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray) -> float:
    n_splits = min(N_INNER_TH_SPLITS, len(np.unique(g_tr)))
    if n_splits < 2:
        return 0.5
    inner_cv = GroupKFold(n_splits=n_splits)
    inner_oof = np.zeros(len(y_tr), dtype=np.float32)
    for itr, iva in inner_cv.split(X_tr, y_tr, g_tr):
        assert set(g_tr[itr]).isdisjoint(set(g_tr[iva]))
        m = clone(base_clf).fit(X_tr[itr], y_tr[itr])
        inner_oof[iva] = m.predict_proba(X_tr[iva])[:, 1]
    return _best_f2_th(y_tr, inner_oof)


def _metrics_dict(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(tn / max(1, tn + fp)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pred_finals": int(y_pred.sum()),
        "true_finals": int(y_true.sum()),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df_l2_raw = pd.read_csv(ROOT / "datasets" / "L2" / "combined.csv")
    df_l3_gt = pd.read_csv(ROOT / "datasets" / "L3" / "combined.csv")
    l2_all_fnames_by_sess = {sid: grp["frame_filename"].tolist() for sid, grp in df_l2_raw.groupby("session_id", sort=False)}
    gt_finals_by_sess = {sid: set(grp[grp["final_frame"] == 1]["frame_filename"].tolist()) for sid, grp in df_l3_gt.groupby("session_id")}

    # Preload read-only caches ONCE into RAM (assert cache_hit=True so caches are never rebuilt)
    sessions_root = str(ROOT / "sessions")
    mem_cache = {}
    for sid, fns in l2_all_fnames_by_sess.items():
        c64 = build_or_load_session_frame_cache(f"{sessions_root}/{sid}", session_id=sid, force_recompute=False)
        hr, st_hr = build_or_load_highres_cache(sid, fns)
        assert st_hr["cache_hit"], f"Expected read-only highres cache hit for {sid}"
        meta_map = _load_session_ocr_meta(sid)
        static_toks = _detect_static_chrome_tokens(list(meta_map.values()))
        ink_small = hr["ink"][:, ::2, ::2].reshape(len(fns), -1).astype(np.float32)
        mem_cache[sid] = {
            "c64": c64,
            "hr": hr,
            "ink_small": ink_small,
            "static_toks": static_toks,
        }
    print(f"Preloaded all 21 read-only caches in {time.time() - t0:.2f}s", flush=True)

    # Extract E2 L2 features from read-only highres cache
    e2_l2_df, e2_l2_groups, _ = extract_e2_l2_features(df_l2_raw)
    df_l2 = df_l2_raw.merge(e2_l2_df, on=["session_id", "frame_filename"], how="left")

    l2_e0_cols = list(L2_ALL_FEATURES)
    l2_e2_cols = list(L2_ALL_FEATURES) + e2_l2_groups["E2_full"]

    l3_e0_cols = list(L3_ALL_FEATURES)
    l3_full_cols = (
        [c for c in L3_ALL_FEATURES if c not in E1_L3_EXACT_DUPS and c != "frames_remaining_in_states"]
        + ["rel_frames_remaining"]
        + E4_WINDOW_FEATURES
        + [f"z_sess_{c}" for c in E1_L3_NORM_COLS]
        + ["active_num_tokens", "active_novel_token_ratio", "next_state_active_ocr_loss", "max_fwd_active_ocr_containment", "next_state_conf_weighted_ocr_loss"]
        + ["next_state_grid_max_mad", "next_state_grid_p95_mad", "ink_erased_next_state", "visual_containment_fwd_ink", "unrecovered_novel_ink_score"]
    )

    def build_l3_fast(state_map: Dict[str, Tuple[str, List[str]]]) -> pd.DataFrame:
        dfs = []
        for sid, (dom, fns) in state_map.items():
            if not fns:
                continue
            mc = mem_cache[sid]
            c64 = mc["c64"]
            state_set = set(fns)
            idxs = [i for i, f in enumerate(c64["frames"]) if f["frame_filename"] in state_set]
            m = len(idxs)
            if m == 0:
                continue

            frames_sel = [c64["frames"][i] for i in idxs]
            vecs = c64["thumbs_gray"][idxs].reshape(m, -1).astype(np.float32)
            mu = vecs.mean(axis=1, keepdims=True)
            xc = vecs - mu
            var = (xc * xc).mean(axis=1, keepdims=True)
            cov = (xc @ xc.T) / vecs.shape[1]
            c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
            sim_mat = np.clip(((2.0 * (mu @ mu.T) + c1) * (2.0 * cov + c2)) / np.maximum((mu * mu + (mu * mu).T + c1) * (var + var.T + c2), 1e-6), 0.0, 1.0)
            np.fill_diagonal(sim_mat, 1.0)

            inks = mc["ink_small"][idxs]
            ink_sums = np.maximum(1.0, inks.sum(axis=1))
            ink_inter = inks @ inks.T
            hr_norm, hr_ink = mc["hr"]["norm"][idxs], mc["hr"]["ink"][idxs]
            static_toks = mc["static_toks"]
            gt_f = gt_finals_by_sess.get(sid, set())

            tok_sets = [set(f.get("tokens", [])) for f in frames_sel]
            act_sets = [t - static_toks for t in tok_sets]
            cell_sets = [set(tuple(c) for c in f.get("spatial_cells", [])) for f in frames_sel]
            ts = np.array([float(f["timestamp_sec"]) for f in frames_sel])

            inks_b = inks > 0.5
            suffix_u = np.zeros_like(inks_b, dtype=bool)
            if m > 1:
                run_u = np.zeros(inks_b.shape[1], dtype=bool)
                for k in range(m - 1, 0, -1):
                    run_u |= inks_b[k]
                    suffix_u[k - 1] = run_u

            cum_t, cum_c, cum_a = set(), set(), set()
            run_max_t = 1
            rows = []
            for k, f in enumerate(frames_sel):
                fn = f["frame_filename"]
                ct, cc, ca = tok_sets[k], cell_sets[k], act_sets[k]
                nt, ut = int(f.get("num_tokens", 0)), int(f.get("unique_tokens", 0))
                run_max_t = max(run_max_t, ut)
                conf_k = float(f.get("mean_conf", 0.0))

                if k > 0:
                    p_dt = max(0.0, ts[k] - ts[k - 1])
                    p_ssim = float(1.0 - sim_mat[k - 1, k])
                    p_ocr = compute_set_jaccard_dist(tok_sets[k - 1], ct)
                    p_lay = compute_set_jaccard_dist(cell_sets[k - 1], cc)
                    p_pres, p_loss = compute_ocr_containment(tok_sets[k - 1], ct)
                else:
                    p_dt, p_ssim, p_ocr, p_lay, p_pres, p_loss = 0.0, 0.0, 0.0, 0.0, 1.0, 0.0

                if k + 1 < m:
                    n_dt = max(0.0, ts[k + 1] - ts[k])
                    n_ssim = float(1.0 - sim_mat[k, k + 1])
                    n_ocr = compute_set_jaccard_dist(ct, tok_sets[k + 1])
                    n_lay = compute_set_jaccard_dist(cc, cell_sets[k + 1])
                    n_pres, n_loss = compute_ocr_containment(ct, tok_sets[k + 1])
                    n_act_loss = compute_ocr_containment(ca, act_sets[k + 1])[1]
                    max_f_ocr = max(compute_ocr_containment(ct, tok_sets[q])[0] for q in range(k + 1, m))
                    max_f_act = max(compute_ocr_containment(ca, act_sets[q])[0] for q in range(k + 1, m))
                    max_f_lay = max(compute_ocr_containment(cc, cell_sets[q])[0] for q in range(k + 1, m))
                    max_f_ssim = float(np.max(sim_mat[k, k + 1:]))
                    max_f_ink = float(np.max(ink_inter[k, k + 1:]) / ink_sums[k])
                    g_max_n, g_p95_n, _ = _grid_8x8_mad_stats(hr_norm[k], hr_norm[k + 1])
                    _, ink_era_n = _ink_added_erased(hr_ink[k], hr_ink[k + 1])
                    cw_loss_n = float(n_act_loss * np.clip(conf_k, 0.0, 1.0))
                else:
                    n_dt, n_ssim, n_ocr, n_lay, n_pres, n_loss = 0.0, 0.0, 0.0, 0.0, 0.0, 1.0
                    n_act_loss, max_f_ocr, max_f_act, max_f_lay, max_f_ssim, max_f_ink = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    g_max_n, g_p95_n, ink_era_n, cw_loss_n = 0.0, 0.0, 1.0, conf_k

                if k == m - 1:
                    w5_ocr, w5_ssim, w10_ocr, w5_ink = 1.0, 1.0, 1.0, 1.0
                else:
                    q5 = next((q for q in range(k + 1, m) if ts[q] - ts[k] >= 5.0), m - 1)
                    q10 = next((q for q in range(k + 1, m) if ts[q] - ts[k] >= 10.0), m - 1)
                    w5_ocr = compute_ocr_containment(ct, tok_sets[q5])[1]
                    w10_ocr = compute_ocr_containment(ct, tok_sets[q10])[1]
                    w5_ssim = float(1.0 - sim_mat[k, q5])
                    w5_ink = float(1.0 - (ink_inter[k, q5] / ink_sums[k]))

                nov_ink = np.logical_and(inks_b[k], ~inks_b[k - 1]) if k > 0 else inks_b[k]
                nsum = float(nov_ink.sum())
                unrec_ink = float(np.logical_and(nov_ink, ~suffix_u[k]).sum() / nsum) if nsum > 0 else 0.0
                nov_t, nov_c, nov_a = len(ct - cum_t), len(cc - cum_c), len(ca - cum_a)
                max_p_ocr = max((1.0 - compute_set_jaccard_dist(tok_sets[p], ct) for p in range(k)), default=0.0)
                max_p_ssim = float(np.max(sim_mat[:k, k])) if k > 0 else 0.0
                cum_t |= ct; cum_c |= cc; cum_a |= ca

                rows.append({
                    "session_id": sid, "domain_type": dom, "frame_filename": fn, "timestamp_sec": ts[k],
                    "final_frame": 1 if fn in gt_f else 0,
                    "num_tokens": float(nt), "unique_tokens": float(ut), "num_boxes": float(f.get("num_boxes", 0)),
                    "mean_conf": conf_k, "spatial_cells_count": float(len(cc)), "spatial_coverage_frac": float(len(cc) / 256.0),
                    "edge_density": float(f.get("edge_density", 0.0)), "foreground_ink_ratio": float(f.get("foreground_ink_ratio", 0.0)),
                    "log_laplacian_var": float(np.log1p(max(0.0, float(f.get("laplacian_var", 0.0))))),
                    "is_first_state": 1.0 if k == 0 else 0.0, "is_last_state": 1.0 if k == m - 1 else 0.0,
                    "state_dt_prev": p_dt, "state_dt_next": n_dt, "prev_state_d_ssim": p_ssim, "next_state_d_ssim": n_ssim,
                    "prev_state_ocr_jaccard_dist": p_ocr, "next_state_ocr_jaccard_dist": n_ocr,
                    "prev_state_layout_iou_dist": p_lay, "next_state_layout_iou_dist": n_lay,
                    "prev_state_ocr_preservation": p_pres, "prev_state_ocr_loss": p_loss,
                    "next_state_ocr_preservation": n_pres, "next_state_ocr_loss": n_loss,
                    "novel_tokens_vs_session": float(nov_t), "novel_token_ratio_vs_session": float(nov_t / max(1, ut)) if ut > 0 else 0.0,
                    "novel_cells_vs_session": float(nov_c), "novel_cell_ratio_vs_session": float(nov_c / max(1, len(cc))) if cc else 0.0,
                    "max_prev_state_ocr_sim": float(max_p_ocr), "max_prev_state_ssim": max_p_ssim,
                    "tokens_vs_running_max": float(ut / max(1, run_max_t)), "rel_state_pos": float(k / max(1, m - 1)),
                    "max_fwd_ocr_containment": float(max_f_ocr), "max_fwd_layout_containment": float(max_f_lay),
                    "max_fwd_ssim": max_f_ssim, "frames_remaining_in_states": float(m - 1 - k),
                    "active_num_tokens": float(len(ca)), "active_novel_token_ratio": float(nov_a / max(1, len(ca))) if ca else 0.0,
                    "next_state_active_ocr_loss": float(n_act_loss), "max_fwd_active_ocr_containment": float(max_f_act),
                    "next_state_conf_weighted_ocr_loss": cw_loss_n,
                    "next_state_grid_max_mad": g_max_n, "next_state_grid_p95_mad": g_p95_n,
                    "ink_erased_next_state": ink_era_n, "visual_containment_fwd_ink": max_f_ink,
                    "unrecovered_novel_ink_score": unrec_ink,
                    "win5s_ocr_loss": w5_ocr, "win5s_d_ssim": w5_ssim, "win10s_ocr_loss": w10_ocr, "win5s_ink_erased": w5_ink,
                })
            dfs.append(pd.DataFrame(rows))
        if not dfs:
            return pd.DataFrame()
        out = pd.concat(dfs, ignore_index=True)
        out, _ = add_e1_session_norm_features(out, E1_L3_NORM_COLS, is_l3=True)
        return out

    gt_state_map = {sid: (str(grp["domain_type"].iloc[0]), grp["frame_filename"].tolist()) for sid, grp in df_l3_gt.groupby("session_id")}
    df_l3_gt_enr = build_l3_fast(gt_state_map)

    folds = get_outer_splits(df_l2, use_loso=False)
    y2 = df_l2["state_frame"].values.astype(int)
    g2 = df_l2["session_id"].values
    d2 = df_l2["domain_type"].astype(str).values
    X2_e0 = df_l2[l2_e0_cols].values.astype(np.float32)
    X2_e2 = df_l2[l2_e2_cols].values.astype(np.float32)
    pos_w2 = max(1, int(len(y2) - y2.sum())) / max(1, int(y2.sum()))
    l2_clf_base = make_experiment_models(pos_w2)["RandomForest"]

    cfg_keys = ["A_E0L2_E0GTL3", "B_E0L2_E0CFL3", "C_E0L2_FullCFL3", "D_E2L2_FullCFL3"]
    oof_store = {k: {"y_true": [], "y_prob": [], "y_pred": [], "fold": [], "sess": [], "dom": [], "l2_retained_finals": 0, "l2_pred_states": 0} for k in cfg_keys}
    verification_log = []
    fold_rows = []

    for f_idx, (tr, va) in enumerate(folds):
        t_f = time.time()
        tr_sessions, va_sessions = set(g2[tr]), set(g2[va])
        assert tr_sessions.isdisjoint(va_sessions)

        # Cross-fit BOTH E0 L2 and E2 L2 strictly inside outer training sessions
        inner_cf = StratifiedGroupKFold(n_splits=6)
        cf_e0 = np.zeros(len(tr), dtype=int)
        cf_e2 = np.zeros(len(tr), dtype=int)
        for itr, iva in inner_cf.split(X2_e0[tr], d2[tr], g2[tr]):
            assert set(g2[tr][itr]).isdisjoint(set(g2[tr][iva]))
            th0 = _tune_th_inner_cv(l2_clf_base, X2_e0[tr][itr], y2[tr][itr], g2[tr][itr])
            m0 = clone(l2_clf_base).fit(X2_e0[tr][itr], y2[tr][itr])
            cf_e0[iva] = (m0.predict_proba(X2_e0[tr][iva])[:, 1] >= th0).astype(int)

            th2 = _tune_th_inner_cv(l2_clf_base, X2_e2[tr][itr], y2[tr][itr], g2[tr][itr])
            m2 = clone(l2_clf_base).fit(X2_e2[tr][itr], y2[tr][itr])
            cf_e2[iva] = (m2.predict_proba(X2_e2[tr][iva])[:, 1] >= th2).astype(int)

        # Critical verification: E2 cross-fit predictions differ from E0 cross-fit AND from GT L2 states
        diff_e0_e2 = int(np.sum(cf_e0 != cf_e2))
        diff_e2_gt = int(np.sum(cf_e2 != y2[tr]))
        assert diff_e0_e2 > 0, "CRITICAL ERROR: E2 cross-fit predictions identical to E0!"
        assert diff_e2_gt > 0, "CRITICAL ERROR: E2 cross-fit predictions identical to GT L2!"

        # Outer L2 fits -> held-out test session predictions
        th_out_e0 = _tune_th_inner_cv(l2_clf_base, X2_e0[tr], y2[tr], g2[tr])
        va_e0 = (clone(l2_clf_base).fit(X2_e0[tr], y2[tr]).predict_proba(X2_e0[va])[:, 1] >= th_out_e0).astype(int)

        th_out_e2 = _tune_th_inner_cv(l2_clf_base, X2_e2[tr], y2[tr], g2[tr])
        va_e2 = (clone(l2_clf_base).fit(X2_e2[tr], y2[tr]).predict_proba(X2_e2[va])[:, 1] >= th_out_e2).astype(int)

        verification_log.append({
            "fold": f_idx,
            "cf_e0_states": int(cf_e0.sum()),
            "cf_e2_states": int(cf_e2.sum()),
            "cf_diff_frames_e0_vs_e2": diff_e0_e2,
            "cf_diff_frames_e2_vs_gt": diff_e2_gt,
            "va_e0_states": int(va_e0.sum()),
            "va_e2_states": int(va_e2.sum()),
            "va_diff_frames_e0_vs_e2": int(np.sum(va_e0 != va_e2)),
            "th_out_e0": round(th_out_e0, 4),
            "th_out_e2": round(th_out_e2, 4),
        })

        def _make_state_map(sub_df, pred_arr):
            tmp = sub_df.copy()
            tmp["_p"] = pred_arr
            return {sid: (str(grp["domain_type"].iloc[0]), grp[grp["_p"] == 1]["frame_filename"].tolist()) for sid, grp in tmp.groupby("session_id")}

        df_tr_sub = df_l2.iloc[tr]
        df_va_sub = df_l2.iloc[va]

        df_l3_cf_e0 = build_l3_fast(_make_state_map(df_tr_sub, cf_e0))
        df_l3_cf_e2 = build_l3_fast(_make_state_map(df_tr_sub, cf_e2))
        df_l3_va_e0 = build_l3_fast(_make_state_map(df_va_sub, va_e0))
        df_l3_va_e2 = build_l3_fast(_make_state_map(df_va_sub, va_e2))

        run_specs = [
            ("A_E0L2_E0GTL3", df_l3_gt_enr[df_l3_gt_enr["session_id"].isin(tr_sessions)], df_l3_va_e0, va_e0, l3_e0_cols),
            ("B_E0L2_E0CFL3", df_l3_cf_e0, df_l3_va_e0, va_e0, l3_e0_cols),
            ("C_E0L2_FullCFL3", df_l3_cf_e0, df_l3_va_e0, va_e0, l3_full_cols),
            ("D_E2L2_FullCFL3", df_l3_cf_e2, df_l3_va_e2, va_e2, l3_full_cols),
        ]

        for cfg_name, l3_tr_df, l3_va_df, va_l2_arr, fcols in run_specs:
            X3_tr = l3_tr_df[fcols].values.astype(np.float32)
            y3_tr = l3_tr_df["final_frame"].values.astype(int)
            g3_tr = l3_tr_df["session_id"].values
            pw3 = max(1, int(len(y3_tr) - y3_tr.sum())) / max(1, int(y3_tr.sum()))
            l3_clf_base = make_experiment_models(pw3)["RandomForest"]
            th_l3 = _tune_th_inner_cv(l3_clf_base, X3_tr, y3_tr, g3_tr)
            l3_clf = clone(l3_clf_base).fit(X3_tr, y3_tr)

            prob_lk = {}
            if not l3_va_df.empty:
                vp = l3_clf.predict_proba(l3_va_df[fcols].values.astype(np.float32))[:, 1]
                for sv, fv, pv in zip(l3_va_df["session_id"].tolist(), l3_va_df["frame_filename"].tolist(), vp):
                    prob_lk[(sv, fv)] = float(pv)

            f_yt, f_yp, f_yd = [], [], []
            f_ret_finals = 0
            for idx_local, (_, row) in enumerate(df_va_sub.iterrows()):
                sr, fr, dr = row["session_id"], row["frame_filename"], row["domain_type"]
                is_gt_final = 1 if fr in gt_finals_by_sess.get(sr, set()) else 0
                if is_gt_final and va_l2_arr[idx_local] == 1:
                    f_ret_finals += 1
                p = prob_lk.get((sr, fr), 0.0)
                pred_f = 1 if p >= th_l3 else 0
                f_yt.append(is_gt_final)
                f_yp.append(p)
                f_yd.append(pred_f)
                oof_store[cfg_name]["y_true"].append(is_gt_final)
                oof_store[cfg_name]["y_prob"].append(p)
                oof_store[cfg_name]["y_pred"].append(pred_f)
                oof_store[cfg_name]["fold"].append(f_idx)
                oof_store[cfg_name]["sess"].append(sr)
                oof_store[cfg_name]["dom"].append(dr)

            oof_store[cfg_name]["l2_retained_finals"] += f_ret_finals
            oof_store[cfg_name]["l2_pred_states"] += int(va_l2_arr.sum())

            fm = _metrics_dict(np.array(f_yt), np.array(f_yp), np.array(f_yd))
            fm.update({
                "config": cfg_name,
                "fold": f_idx,
                "l2_pred_states": int(va_l2_arr.sum()),
                "upstream_final_retention": round(f_ret_finals / max(1, sum(f_yt)), 4),
                "conditional_l3_recall": round(fm["tp"] / max(1, f_ret_finals), 4),
            })
            fold_rows.append(fm)

        print(f"Fold {f_idx + 1}/7 complete in {time.time() - t_f:.1f}s (E0 vs E2 cf diff={diff_e0_e2}, va diff={int(np.sum(va_e0 != va_e2))})", flush=True)

    # Aggregate results
    df_folds = pd.DataFrame(fold_rows)
    df_folds.to_csv(OUT_DIR / "abcd_fold_metrics.csv", index=False)

    summary_rows = []
    domain_rows = []
    for cfg_name in cfg_keys:
        r = oof_store[cfg_name]
        yt, yp, yd = np.array(r["y_true"]), np.array(r["y_prob"]), np.array(r["y_pred"])
        m = _metrics_dict(yt, yp, yd)
        f_sub = df_folds[df_folds["config"] == cfg_name]
        m.update({
            "config": cfg_name,
            "l2_pred_states": r["l2_pred_states"],
            "upstream_final_retention": round(r["l2_retained_finals"] / max(1, int(yt.sum())), 4),
            "conditional_l3_recall": round(m["tp"] / max(1, r["l2_retained_finals"]), 4),
            "fold_f2_mean": round(float(f_sub["f2"].mean()), 4),
            "fold_f2_std": round(float(f_sub["f2"].std()), 4),
            "fold_f1_mean": round(float(f_sub["f1"].mean()), 4),
            "fold_f1_std": round(float(f_sub["f1"].std()), 4),
            "fold_pr_auc_mean": round(float(f_sub["pr_auc"].mean()), 4),
            "fold_pr_auc_std": round(float(f_sub["pr_auc"].std()), 4),
            "fold_roc_auc_mean": round(float(f_sub["roc_auc"].mean()), 4),
            "fold_roc_auc_std": round(float(f_sub["roc_auc"].std()), 4),
        })
        summary_rows.append(m)

        tmp = pd.DataFrame({"dom": r["dom"], "yt": yt, "yp": yp, "yd": yd})
        for dom in ["Slides", "Math", "Coding"]:
            g = tmp[tmp["dom"] == dom]
            dm = _metrics_dict(g["yt"].values, g["yp"].values, g["yd"].values)
            dm.update({"config": cfg_name, "domain": dom})
            domain_rows.append(dm)

    df_summary = pd.DataFrame(summary_rows)
    df_domain = pd.DataFrame(domain_rows)
    df_summary.to_csv(OUT_DIR / "abcd_summary.csv", index=False)
    df_domain.to_csv(OUT_DIR / "abcd_per_domain.csv", index=False)
    (OUT_DIR / "verification_log.json").write_text(json.dumps(verification_log, indent=2), encoding="utf-8")

    print("\n=== FINAL A/B/C/D SUMMARY ===")
    print(df_summary[["config", "l2_pred_states", "upstream_final_retention", "conditional_l3_recall", "f2", "f1", "recall", "precision", "specificity", "pr_auc", "roc_auc", "fold_f2_mean", "fold_f2_std"]].to_string(index=False))
    print("\n=== PER-DOMAIN SUMMARY ===")
    print(df_domain[["config", "domain", "f2", "f1", "recall", "precision", "pr_auc", "roc_auc", "pred_finals"]].to_string(index=False))
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

