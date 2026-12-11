"""
Step 1: Deterministic Configuration C Replay, Exact Verification, & Native RF Tree-Path Contributions.

Strictly isolated under `experiments/fp_root_cause_c/`.
Reuses `experiments/fe_e1_e4/` & `experiments/final_validation_abcd/` logic read-only.
Asserts exact match with `abcd_fold_metrics.csv` (`TP=305, FP=668, FN=89, TN=3450`).
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent
MODELS_DIR = OUT_DIR / "models"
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
)
from experiments.fe_e1_e4.features_e4_e2e import E4_WINDOW_FEATURES
from modules.features.frame_cache import build_or_load_session_frame_cache
from modules.features.l2_extractor import L2_ALL_FEATURES
from modules.features.l3_extractor import L3_ALL_FEATURES
from modules.features.pairwise_utils import compute_ocr_containment, compute_set_jaccard_dist
from sklearn.metrics import fbeta_score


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


def _compute_native_rf_contributions(rf_clf, X_imp: np.ndarray, n_features: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact tree-path additive contributions (Saabas / TreeInterpreter method):
      pred_prob[i] == bias[i] + sum_j contrib[i, j]
    Also counts parent->child split feature pairs across all trees.
    """
    n_samples = X_imp.shape[0]
    n_trees = len(rf_clf.estimators_)
    bias = np.zeros(n_samples, dtype=np.float64)
    contrib = np.zeros((n_samples, n_features), dtype=np.float64)
    pair_counts = np.zeros((n_features, n_features), dtype=np.int64)

    for est in rf_clf.estimators_:
        tree = est.tree_
        vals = tree.value[:, 0, :]
        denom = np.maximum(1e-12, vals[:, 0] + vals[:, 1])
        node_prob = vals[:, 1] / denom
        bias += node_prob[0]

        csc = est.decision_path(X_imp).tocsc()
        children_left = tree.children_left
        children_right = tree.children_right
        features = tree.feature

        for u in range(tree.node_count):
            left = children_left[u]
            if left == -1:
                continue
            right = children_right[u]
            feat_u = features[u]

            left_rows = csc[:, left].indices
            if len(left_rows) > 0:
                contrib[left_rows, feat_u] += (node_prob[left] - node_prob[u])
            right_rows = csc[:, right].indices
            if len(right_rows) > 0:
                contrib[right_rows, feat_u] += (node_prob[right] - node_prob[u])

            if children_left[left] != -1:
                pair_counts[feat_u, features[left]] += 1
            if children_left[right] != -1:
                pair_counts[feat_u, features[right]] += 1

    bias /= n_trees
    contrib /= n_trees

    rf_probs = rf_clf.predict_proba(X_imp)[:, 1]
    max_err = float(np.max(np.abs((bias + contrib.sum(axis=1)) - rf_probs)))
    assert max_err < 1e-5, f"Tree-path contribution mismatch: max_err={max_err}"
    return bias, contrib, pair_counts


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df_l2_raw = pd.read_csv(ROOT / "datasets" / "L2" / "combined.csv")
    df_l3_gt = pd.read_csv(ROOT / "datasets" / "L3" / "combined.csv")
    assert len(df_l2_raw) == 4512, f"Expected 4512 L2 rows, got {len(df_l2_raw)}"
    assert len(df_l3_gt) == 1106, f"Expected 1106 L3 GT rows, got {len(df_l3_gt)}"

    # Verify every original image path exists on disk
    img_paths = [
        str(ROOT / "sessions" / sid / "candidate_frames" / fn)
        for sid, fn in zip(df_l2_raw["session_id"].tolist(), df_l2_raw["frame_filename"].tolist())
    ]
    missing_imgs = [p for p in img_paths if not os.path.isfile(p)]
    assert not missing_imgs, f"Missing {len(missing_imgs)} candidate images, e.g. {missing_imgs[:3]}"

    l2_all_fnames_by_sess = {sid: grp["frame_filename"].tolist() for sid, grp in df_l2_raw.groupby("session_id", sort=False)}
    gt_finals_by_sess = {sid: set(grp[grp["final_frame"] == 1]["frame_filename"].tolist()) for sid, grp in df_l3_gt.groupby("session_id")}

    # Preload read-only caches
    sessions_root = str(ROOT / "sessions")
    mem_cache = {}
    for sid, fns in l2_all_fnames_by_sess.items():
        c64 = build_or_load_session_frame_cache(f"{sessions_root}/{sid}", session_id=sid, force_recompute=False)
        hr, st_hr = build_or_load_highres_cache(sid, fns)
        assert st_hr["cache_hit"], f"Expected read-only highres cache hit for {sid}"
        meta_map = _load_session_ocr_meta(sid)
        static_toks = _detect_static_chrome_tokens(list(meta_map.values()))
        ink_small = hr["ink"][:, ::2, ::2].reshape(len(fns), -1).astype(np.float32)
        mem_cache[sid] = {"c64": c64, "hr": hr, "ink_small": ink_small, "static_toks": static_toks}

    df_l2 = df_l2_raw.copy()
    df_l2["orig_l2_row_idx"] = np.arange(len(df_l2), dtype=int)
    df_l2["img_path"] = img_paths
    df_l2["gt_final"] = [
        1 if fn in gt_finals_by_sess.get(sid, set()) else 0
        for sid, fn in zip(df_l2["session_id"].tolist(), df_l2["frame_filename"].tolist())
    ]

    l2_e0_cols = list(L2_ALL_FEATURES)
    l3_full_cols = (
        [c for c in L3_ALL_FEATURES if c not in E1_L3_EXACT_DUPS and c != "frames_remaining_in_states"]
        + ["rel_frames_remaining"]
        + E4_WINDOW_FEATURES
        + [f"z_sess_{c}" for c in E1_L3_NORM_COLS]
        + ["active_num_tokens", "active_novel_token_ratio", "next_state_active_ocr_loss", "max_fwd_active_ocr_containment", "next_state_conf_weighted_ocr_loss"]
        + ["next_state_grid_max_mad", "next_state_grid_p95_mad", "ink_erased_next_state", "visual_containment_fwd_ink", "unrecovered_novel_ink_score"]
    )
    assert len(l3_full_cols) == 51, f"Expected 51 L3 features, got {len(l3_full_cols)}"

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

    # Load reference fold metrics for strict verification
    ref_df = pd.read_csv(ROOT / "experiments" / "final_validation_abcd" / "outputs" / "abcd_fold_metrics.csv")
    ref_c = ref_df[ref_df["config"] == "C_E0L2_FullCFL3"].set_index("fold")
    assert len(ref_c) == 7

    folds = get_outer_splits(df_l2, use_loso=False)
    X2_e0 = df_l2[l2_e0_cols].values.astype(np.float32)
    y2 = df_l2["state_frame"].values.astype(int)
    g2 = df_l2["session_id"].values
    d2 = df_l2["domain_type"].astype(str).values
    pos_w2 = max(1, int(len(y2) - y2.sum())) / max(1, int(y2.sum()))
    l2_clf_base = make_experiment_models(pos_w2)["RandomForest"]

    oof_rows_4512 = []
    l3_va_dfs = []
    l3_biases = []
    l3_contribs = []
    total_pair_counts = np.zeros((len(l3_full_cols), len(l3_full_cols)), dtype=np.int64)
    fold_summary = []

    for f_idx, (tr, va) in enumerate(folds):
        tr_sessions, va_sessions = set(g2[tr]), set(g2[va])
        assert tr_sessions.isdisjoint(va_sessions)

        # Inner 6-fold cross-fitting strictly inside outer training sessions
        inner_cf = StratifiedGroupKFold(n_splits=6)
        cf_e0 = np.zeros(len(tr), dtype=int)
        for itr, iva in inner_cf.split(X2_e0[tr], d2[tr], g2[tr]):
            assert set(g2[tr][itr]).isdisjoint(set(g2[tr][iva]))
            th0 = _tune_th_inner_cv(l2_clf_base, X2_e0[tr][itr], y2[tr][itr], g2[tr][itr])
            m0 = clone(l2_clf_base).fit(X2_e0[tr][itr], y2[tr][itr])
            cf_e0[iva] = (m0.predict_proba(X2_e0[tr][iva])[:, 1] >= th0).astype(int)

        # Outer E0 L2 fit -> held-out test predictions
        th_out_e0 = _tune_th_inner_cv(l2_clf_base, X2_e0[tr], y2[tr], g2[tr])
        m_out_e0 = clone(l2_clf_base).fit(X2_e0[tr], y2[tr])
        va_e0_prob = m_out_e0.predict_proba(X2_e0[va])[:, 1]
        va_e0 = (va_e0_prob >= th_out_e0).astype(int)

        def _make_state_map(sub_df, pred_arr):
            tmp = sub_df.copy()
            tmp["_p"] = pred_arr
            return {sid: (str(grp["domain_type"].iloc[0]), grp[grp["_p"] == 1]["frame_filename"].tolist()) for sid, grp in tmp.groupby("session_id")}

        df_tr_sub = df_l2.iloc[tr]
        df_va_sub = df_l2.iloc[va]

        df_l3_cf_e0 = build_l3_fast(_make_state_map(df_tr_sub, cf_e0))
        df_l3_va_e0 = build_l3_fast(_make_state_map(df_va_sub, va_e0))

        X3_tr = df_l3_cf_e0[l3_full_cols].values.astype(np.float32)
        y3_tr = df_l3_cf_e0["final_frame"].values.astype(int)
        g3_tr = df_l3_cf_e0["session_id"].values
        pw3 = max(1, int(len(y3_tr) - y3_tr.sum())) / max(1, int(y3_tr.sum()))
        l3_clf_base = make_experiment_models(pw3)["RandomForest"]
        th_l3 = _tune_th_inner_cv(l3_clf_base, X3_tr, y3_tr, g3_tr)
        l3_clf = clone(l3_clf_base).fit(X3_tr, y3_tr)

        # Persist fold model bundle
        joblib.dump(
            {
                "pipeline": l3_clf,
                "th_l3": th_l3,
                "th_l2": th_out_e0,
                "features": l3_full_cols,
                "tr_sessions": sorted(tr_sessions),
                "va_sessions": sorted(va_sessions),
            },
            MODELS_DIR / f"fold_{f_idx}_l3_bundle.joblib",
        )

        # Native exact RF tree-path contributions on held-out df_l3_va_e0
        X3_va_imp = l3_clf.named_steps["imp"].transform(df_l3_va_e0[l3_full_cols].values.astype(np.float32))
        va_probs = l3_clf.predict_proba(df_l3_va_e0[l3_full_cols].values.astype(np.float32))[:, 1]
        bias_va, contrib_va, pair_va = _compute_native_rf_contributions(
            l3_clf.named_steps["clf"], X3_va_imp, len(l3_full_cols)
        )
        total_pair_counts += pair_va

        # Map original L2 identifiers onto df_l3_va_e0
        id_cols = ["session_id", "frame_filename", "orig_l2_row_idx", "frame_id", "chronological_idx", "state_frame", "img_path"]
        va_l3_enriched = df_l3_va_e0.merge(
            df_va_sub[id_cols].rename(columns={"state_frame": "gt_l2_state"}),
            on=["session_id", "frame_filename"],
            how="left",
        )
        va_l3_enriched["fold"] = f_idx
        va_l3_enriched["pred_l3_prob"] = va_probs
        va_l3_enriched["th_l3"] = th_l3
        va_l3_enriched["pred_final"] = (va_probs >= th_l3).astype(int)
        va_l3_enriched["l3_group"] = [
            "TP" if (gt == 1 and pr == 1) else ("FP" if (gt == 0 and pr == 1) else ("FN_in_L3" if (gt == 1 and pr == 0) else "TN_in_L3"))
            for gt, pr in zip(va_l3_enriched["final_frame"].tolist(), va_l3_enriched["pred_final"].tolist())
        ]
        l3_va_dfs.append(va_l3_enriched)
        l3_biases.append(bias_va)
        l3_contribs.append(contrib_va)

        prob_lk = {
            (sv, fv): float(pv)
            for sv, fv, pv in zip(va_l3_enriched["session_id"].tolist(), va_l3_enriched["frame_filename"].tolist(), va_probs)
        }

        f_yt, f_yp, f_yd = [], [], []
        for idx_local, (_, row) in enumerate(df_va_sub.iterrows()):
            sr, fr = row["session_id"], row["frame_filename"]
            l2_pred = int(va_e0[idx_local])
            l2_prob = float(va_e0_prob[idx_local])
            l3_prob = prob_lk.get((sr, fr), 0.0)
            pred_f = 1 if (l2_pred == 1 and l3_prob >= th_l3) else 0
            gt_f = int(row["gt_final"])
            gt_l2 = int(row["state_frame"])

            if gt_f == 1 and pred_f == 1:
                e2e_grp, pipe_sub = "TP", "TP"
            elif gt_f == 0 and pred_f == 1:
                e2e_grp, pipe_sub = "FP", "FP"
            elif gt_f == 1 and pred_f == 0:
                e2e_grp = "FN"
                pipe_sub = "FN_dropped_by_L2" if l2_pred == 0 else "FN_rejected_by_L3"
            else:
                e2e_grp = "TN"
                pipe_sub = "TN_filtered_by_L2" if l2_pred == 0 else "TN_rejected_by_L3"

            f_yt.append(gt_f)
            f_yp.append(l3_prob)
            f_yd.append(pred_f)

            oof_rows_4512.append({
                "orig_l2_row_idx": int(row["orig_l2_row_idx"]),
                "session_id": sr,
                "domain_type": row["domain_type"],
                "frame_id": row["frame_id"],
                "frame_filename": fr,
                "timestamp_sec": float(row["timestamp_sec"]),
                "chronological_idx": int(row["chronological_idx"]),
                "img_path": row["img_path"],
                "fold": f_idx,
                "gt_l2_state": gt_l2,
                "pred_l2_prob": l2_prob,
                "th_l2": th_out_e0,
                "pred_l2_state": l2_pred,
                "gt_final": gt_f,
                "pred_l3_prob": l3_prob,
                "th_l3": th_l3,
                "pred_final": pred_f,
                "e2e_group": e2e_grp,
                "pipeline_subgroup": pipe_sub,
            })

        tn_f, fp_f, fn_f, tp_f = confusion_matrix(f_yt, f_yd, labels=[0, 1]).ravel()
        ref_row = ref_c.loc[f_idx]
        assert int(tp_f) == int(ref_row["tp"]), f"Fold {f_idx} TP mismatch: {tp_f} vs {ref_row['tp']}"
        assert int(fp_f) == int(ref_row["fp"]), f"Fold {f_idx} FP mismatch: {fp_f} vs {ref_row['fp']}"
        assert int(fn_f) == int(ref_row["fn"]), f"Fold {f_idx} FN mismatch: {fn_f} vs {ref_row['fn']}"
        assert int(tn_f) == int(ref_row["tn"]), f"Fold {f_idx} TN mismatch: {tn_f} vs {ref_row['tn']}"
        assert int(va_e0.sum()) == int(ref_row["l2_pred_states"]), f"Fold {f_idx} L2 states mismatch"

        fold_summary.append({
            "fold": f_idx,
            "tp": int(tp_f), "fp": int(fp_f), "fn": int(fn_f), "tn": int(tn_f),
            "l2_pred_states": int(va_e0.sum()),
            "th_l2": round(th_out_e0, 4),
            "th_l3": round(th_l3, 4),
            "mean_tree_bias": round(float(bias_va.mean()), 5),
        })
        print(f"Fold {f_idx}/6 verified exact match: TP={tp_f}, FP={fp_f}, FN={fn_f}, TN={tn_f}, th_l3={th_l3:.3f}", flush=True)

    df_oof = pd.DataFrame(oof_rows_4512).sort_values("orig_l2_row_idx").reset_index(drop=True)
    df_l3_mat = pd.concat(l3_va_dfs, ignore_index=True)
    all_bias = np.concatenate(l3_biases, axis=0)
    all_contrib = np.vstack(l3_contribs)

    # Global exact assertions
    assert len(df_oof) == 4512
    assert len(df_l3_mat) == 2613
    assert int((df_oof["e2e_group"] == "TP").sum()) == 305
    assert int((df_oof["e2e_group"] == "FP").sum()) == 668
    assert int((df_oof["e2e_group"] == "FN").sum()) == 89
    assert int((df_oof["e2e_group"] == "TN").sum()) == 3450
    assert int((df_l3_mat["l3_group"] == "TP").sum()) == 305
    assert int((df_l3_mat["l3_group"] == "FP").sum()) == 668
    assert int((df_l3_mat["l3_group"] == "FN_in_L3").sum()) == 63
    assert int((df_l3_mat["l3_group"] == "TN_in_L3").sum()) == 1577

    # Save verified snapshots
    df_oof.to_csv(OUT_DIR / "oof_predictions_4512.csv", index=False)
    meta_cols_front = [
        "orig_l2_row_idx", "session_id", "domain_type", "frame_id", "frame_filename",
        "timestamp_sec", "chronological_idx", "img_path", "fold",
        "gt_l2_state", "final_frame", "pred_l3_prob", "th_l3", "pred_final", "l3_group",
    ]
    df_l3_mat = df_l3_mat[meta_cols_front + l3_full_cols]
    df_l3_mat.to_csv(OUT_DIR / "l3_feature_matrix_2613x51.csv", index=False)

    np.savez_compressed(
        OUT_DIR / "l3_tree_contributions_2613x51.npz",
        orig_l2_row_idx=df_l3_mat["orig_l2_row_idx"].values,
        bias=all_bias,
        contributions=all_contrib,
        features=np.array(l3_full_cols),
        pair_counts=total_pair_counts,
    )
    (OUT_DIR / "replay_verification.json").write_text(
        json.dumps({"verified_exact_match": True, "runtime_sec": round(time.time() - t0, 2), "folds": fold_summary}, indent=2),
        encoding="utf-8",
    )
    print(f"\nEXACT REPRODUCTION VERIFIED: TP=305, FP=668, FN=89, TN=3450 in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

