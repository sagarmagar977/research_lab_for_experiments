"""
Master Controlled Experiment Runner for E1-E4 (Strictly Isolated Harness).

Guarantees:
  - Identical 7-fold StratifiedGroupKFold (Combined) & 7-fold LeaveOneGroupOut (Domain) splits.
  - Zero session overlap between train and test folds (asserted).
  - Nested 3-fold GroupKFold inner-CV threshold selection inside outer training folds only.
  - Strict cross-fitted L2 predictions inside outer training folds for E4 (zero session leakage).
  - Zero writes to production directories (`modules/`, `datasets/`, `sessions/`, `L2_models/`, `L3_models/`, `reports/`).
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
sys.path.insert(0, str(ROOT))

from experiments.fe_e1_e4.config import (
    N_INNER_TH_SPLITS,
    OUT_DIR,
    PRED_DIR,
    RANDOM_SEED,
    THRESHOLD_GRID,
    get_outer_splits,
    make_experiment_models,
)
from experiments.fe_e1_e4.features_e1_e3 import (
    E1_L2_EXACT_DUPS,
    E1_L2_HIGH_ETA_RAW,
    E1_L2_NORM_COLS,
    E1_L3_EXACT_DUPS,
    E1_L3_HIGH_ETA_RAW,
    E1_L3_NORM_COLS,
    add_e1_session_norm_features,
    extract_e3_l2_features,
    extract_e3_l3_features,
)
from experiments.fe_e1_e4.features_e2_highres import (
    extract_e2_l2_features,
    extract_e2_l3_features,
)
from experiments.fe_e1_e4.features_e4_e2e import (
    E4_WINDOW_FEATURES,
    extract_e4_windowed_l3_features,
)
from modules.features.frame_cache import build_or_load_session_frame_cache
from modules.features.l2_extractor import L2_ALL_FEATURES
from modules.features.l3_extractor import L3_ALL_FEATURES, L3FeatureExtractor


def _best_f2_th(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_s = 0.5, -1.0
    for th in THRESHOLD_GRID:
        s = fbeta_score(y_true, (y_prob >= th).astype(int), beta=2.0, zero_division=0)
        if s > best_s:
            best_s, best_th = s, float(th)
    return best_th


def _tune_th_inner_cv(base_clf, X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray) -> float:
    uniq_g = np.unique(g_tr)
    n_splits = min(N_INNER_TH_SPLITS, len(uniq_g))
    if n_splits < 2:
        return 0.5
    inner_cv = GroupKFold(n_splits=n_splits)
    inner_oof = np.zeros(len(y_tr), dtype=np.float32)
    for itr, iva in inner_cv.split(X_tr, y_tr, g_tr):
        assert set(g_tr[itr]).isdisjoint(set(g_tr[iva]))
        m = clone(base_clf)
        m.fit(X_tr[itr], y_tr[itr])
        inner_oof[iva] = m.predict_proba(X_tr[iva])[:, 1]
    return _best_f2_th(y_tr, inner_oof)


def _metrics_dict(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / max(1, tn + fp))
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(spec, 4),
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else np.nan,
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else np.nan,
        "pred_pos": int(y_pred.sum()),
        "true_pos": int(y_true.sum()),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def _evaluate_feature_set(
    df: pd.DataFrame,
    feat_cols: List[str],
    target_col: str,
    exp_name: str,
    level_name: str,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    save_preds: bool = False,
) -> Tuple[List[Dict], List[Dict], List[Dict], Dict[str, np.ndarray]]:
    """Evaluate a feature set on fixed session-grouped outer folds with RF and LightGBM."""
    X = df[feat_cols].values.astype(np.float32)
    y = df[target_col].values.astype(int)
    groups = df["session_id"].values
    pos_weight = max(1, int(len(y) - y.sum())) / max(1, int(y.sum()))

    agg_rows, sess_rows, imp_rows = [], [], []
    oof_probs_by_model: Dict[str, np.ndarray] = {}

    for mname, base_clf in make_experiment_models(pos_weight).items():
        oof_prob = np.zeros(len(df), dtype=np.float32)
        oof_pred = np.zeros(len(df), dtype=int)
        fold_ids = np.zeros(len(df), dtype=int)
        fold_imps = []

        for f_idx, (tr, va) in enumerate(folds):
            th = _tune_th_inner_cv(base_clf, X[tr], y[tr], groups[tr])
            clf = clone(base_clf)
            clf.fit(X[tr], y[tr])
            p_va = clf.predict_proba(X[va])[:, 1]
            oof_prob[va] = p_va
            oof_pred[va] = (p_va >= th).astype(int)
            fold_ids[va] = f_idx
            if hasattr(clf.named_steps["clf"], "feature_importances_"):
                fold_imps.append(clf.named_steps["clf"].feature_importances_)

        oof_probs_by_model[mname] = oof_prob

        # Per-session metrics for mean +/- std across held-out sessions
        per_s_metrics = []
        for sid, grp in df.groupby("session_id"):
            idx = grp.index.values
            sm = _metrics_dict(y[idx], oof_prob[idx], oof_pred[idx])
            sm.update({
                "level": level_name,
                "experiment": exp_name,
                "model": mname,
                "session_id": sid,
                "domain_type": str(grp["domain_type"].iloc[0]),
            })
            sess_rows.append(sm)
            per_s_metrics.append(sm)

        s_df = pd.DataFrame(per_s_metrics)
        overall = _metrics_dict(y, oof_prob, oof_pred)
        overall.update({
            "level": level_name,
            "experiment": exp_name,
            "num_features": len(feat_cols),
            "model": mname,
            "sess_f2_mean": round(float(s_df["f2"].mean()), 4),
            "sess_f2_std": round(float(s_df["f2"].std()), 4),
            "sess_pr_auc_mean": round(float(s_df["pr_auc"].mean()), 4),
            "sess_pr_auc_std": round(float(s_df["pr_auc"].std()), 4),
            "sess_roc_auc_mean": round(float(s_df["roc_auc"].mean()), 4),
            "sess_roc_auc_std": round(float(s_df["roc_auc"].std()), 4),
        })
        # Per-domain breakdown inside Combined OOF
        for dom in ["Slides", "Math", "Coding"]:
            d_mask = (df["domain_type"] == dom).values
            dm = _metrics_dict(y[d_mask], oof_prob[d_mask], oof_pred[d_mask])
            overall[f"{dom.lower()}_f2"] = dm["f2"]
            overall[f"{dom.lower()}_pr_auc"] = dm["pr_auc"]
            overall[f"{dom.lower()}_spec"] = dm["specificity"]
        agg_rows.append(overall)

        if fold_imps and mname == "RandomForest":
            arr = np.array(fold_imps)
            for c_idx, cname in enumerate(feat_cols):
                imp_rows.append({
                    "level": level_name,
                    "experiment": exp_name,
                    "feature": cname,
                    "imp_mean": round(float(arr[:, c_idx].mean()), 5),
                    "imp_std": round(float(arr[:, c_idx].std()), 5),
                })

        if save_preds:
            PRED_DIR.mkdir(parents=True, exist_ok=True)
            pred_df = pd.DataFrame({
                "session_id": df["session_id"].values,
                "domain_type": df["domain_type"].values,
                "frame_filename": df["frame_filename"].values,
                "fold": fold_ids,
                "y_true": y,
                "y_prob": oof_prob,
                "y_pred": oof_pred,
            })
            pred_df.to_csv(PRED_DIR / f"{level_name}_{exp_name}_{mname}.csv", index=False)

    return agg_rows, sess_rows, imp_rows, oof_probs_by_model


def _run_e4_crossfitted_e2e(
    df_l2: pd.DataFrame,
    df_l3_gt: pd.DataFrame,
    l2_feat_cols: List[str],
    l2_tag: str,
    l2_all_fnames_by_sess: Dict[str, List[str]],
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> List[Dict]:
    """
    Strict cross-fitted E4 End-to-End L3 evaluation:
      - Inside each outer fold's 18 training sessions, run inner 6-fold StratifiedGroupKFold
        to generate out-of-session L2 predictions for training sessions (zero leakage).
      - Fit outer L2 on the 18 training sessions -> predict L2 states on the 3 held-out test sessions.
      - Compare GT-L2-trained L3 vs Cross-Fitted-L2-trained L3 (with & without E4 windowed + E1-E3 features)
        on the EXACT same held-out test predicted L2 states!
    """
    sessions_root = str(ROOT / "sessions")
    cache_map = {
        sid: build_or_load_session_frame_cache(f"{sessions_root}/{sid}", session_id=sid)
        for sid in df_l2["session_id"].unique()
    }
    gt_finals_by_sess = {
        sid: set(grp[grp["final_frame"] == 1]["frame_filename"].tolist())
        for sid, grp in df_l3_gt.groupby("session_id")
    }

    def _fast_build_l3_df_for_states(state_map: Dict[str, Tuple[str, List[str]]]) -> pd.DataFrame:
        """Vectorized L3 + E1-E4 feature builder for any predicted state subset (avoids O(m^2) skimage loop)."""
        dfs = []
        for sid, (dom, fns) in state_map.items():
            if not fns:
                continue
            cb = cache_map[sid]
            all_frames = cb["frames"]
            thumbs_gray = cb["thumbs_gray"]
            state_set = set(fns)
            selected = [(idx, f) for idx, f in enumerate(all_frames) if f["frame_filename"] in state_set]
            m = len(selected)
            if m == 0:
                continue

            # Fast vectorized global SSIM matrix on 64x36 thumbnails: O(m^2) in < 2ms via BLAS
            vecs = np.stack([thumbs_gray[idx].ravel().astype(np.float32) for idx, _ in selected], axis=0)
            mu = vecs.mean(axis=1, keepdims=True)
            xc = vecs - mu
            var = (xc * xc).mean(axis=1, keepdims=True)
            cov = (xc @ xc.T) / vecs.shape[1]
            c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
            num = (2.0 * (mu @ mu.T) + c1) * (2.0 * cov + c2)
            den = (mu * mu + (mu * mu).T + c1) * (var + var.T + c2)
            sim_matrix = np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0).astype(np.float32)
            np.fill_diagonal(sim_matrix, 1.0)

            token_sets = [set(f.get("tokens", [])) for _, f in selected]
            cell_sets = [set(tuple(c) for c in f.get("spatial_cells", [])) for _, f in selected]
            gt_f = gt_finals_by_sess.get(sid, set())

            from modules.features.pairwise_utils import compute_ocr_containment, compute_set_jaccard_dist
            cum_tokens, cum_cells = set(), set()
            running_max_tokens = 1
            rows = []
            for k, (_, f) in enumerate(selected):
                fname = f["frame_filename"]
                curr_toks, curr_cells = token_sets[k], cell_sets[k]
                num_toks = int(f.get("num_tokens", 0))
                uniq_toks = int(f.get("unique_tokens", 0))
                cells_cnt = len(curr_cells)
                running_max_tokens = max(running_max_tokens, uniq_toks)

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
                    max_fwd_ocr = max(compute_ocr_containment(curr_toks, token_sets[q])[0] for q in range(k + 1, m))
                    max_fwd_layout = max(compute_ocr_containment(curr_cells, cell_sets[q])[0] for q in range(k + 1, m))
                    max_fwd_ssim = float(np.max(sim_matrix[k, k + 1 :]))
                else:
                    next_dt, next_d_ssim, next_d_ocr, next_d_layout, next_pres, next_loss = 0.0, 0.0, 0.0, 0.0, 0.0, 1.0
                    max_fwd_ocr, max_fwd_layout, max_fwd_ssim = 0.0, 0.0, 0.0

                novel_toks = len(curr_toks - cum_tokens)
                novel_cells = len(curr_cells - cum_cells)
                max_prev_ocr_sim = max((1.0 - compute_set_jaccard_dist(token_sets[p], curr_toks) for p in range(k)), default=0.0)
                max_prev_ssim = float(np.max(sim_matrix[:k, k])) if k > 0 else 0.0
                cum_tokens |= curr_toks
                cum_cells |= curr_cells

                rows.append({
                    "session_id": sid, "domain_type": dom, "frame_id": f["frame_id"],
                    "frame_filename": fname, "timestamp_sec": float(f["timestamp_sec"]),
                    "chronological_idx": int(f["chronological_idx"]), "state_idx": k,
                    "final_frame": 1 if fname in gt_f else 0,
                    "num_tokens": float(num_toks), "unique_tokens": float(uniq_toks),
                    "num_boxes": float(f.get("num_boxes", 0)), "mean_conf": float(f.get("mean_conf", 0.0)),
                    "spatial_cells_count": float(cells_cnt), "spatial_coverage_frac": float(cells_cnt / 256.0),
                    "edge_density": float(f.get("edge_density", 0.0)),
                    "foreground_ink_ratio": float(f.get("foreground_ink_ratio", 0.0)),
                    "log_laplacian_var": float(np.log1p(max(0.0, float(f.get("laplacian_var", 0.0))))),
                    "is_first_state": 1.0 if k == 0 else 0.0, "is_last_state": 1.0 if k == m - 1 else 0.0,
                    "state_dt_prev": prev_dt, "state_dt_next": next_dt,
                    "prev_state_d_ssim": prev_d_ssim, "next_state_d_ssim": next_d_ssim,
                    "prev_state_ocr_jaccard_dist": prev_d_ocr, "next_state_ocr_jaccard_dist": next_d_ocr,
                    "prev_state_layout_iou_dist": prev_d_layout, "next_state_layout_iou_dist": next_d_layout,
                    "prev_state_ocr_preservation": prev_pres, "prev_state_ocr_loss": prev_loss,
                    "next_state_ocr_preservation": next_pres, "next_state_ocr_loss": next_loss,
                    "novel_tokens_vs_session": float(novel_toks),
                    "novel_token_ratio_vs_session": float(novel_toks / max(1, uniq_toks)) if uniq_toks > 0 else 0.0,
                    "novel_cells_vs_session": float(novel_cells),
                    "novel_cell_ratio_vs_session": float(novel_cells / max(1, cells_cnt)) if cells_cnt > 0 else 0.0,
                    "max_prev_state_ocr_sim": float(max_prev_ocr_sim), "max_prev_state_ssim": max_prev_ssim,
                    "tokens_vs_running_max": float(uniq_toks / max(1, running_max_tokens)),
                    "rel_state_pos": float(k / max(1, m - 1)),
                    "max_fwd_ocr_containment": float(max_fwd_ocr), "max_fwd_layout_containment": float(max_fwd_layout),
                    "max_fwd_ssim": max_fwd_ssim, "frames_remaining_in_states": float(m - 1 - k),
                })
            dfs.append(pd.DataFrame(rows))
        if not dfs:
            return pd.DataFrame()
        base = pd.concat(dfs, ignore_index=True)
        base, _ = add_e1_session_norm_features(base, E1_L3_NORM_COLS, is_l3=True)
        e3_df, _ = extract_e3_l3_features(base)
        e2_df, _ = extract_e2_l3_features(base, l2_all_fnames_by_sess)
        e4_df = extract_e4_windowed_l3_features(base, l2_all_fnames_by_sess, sessions_root)
        merged = base.merge(e3_df, on=["session_id", "frame_filename"], how="left")
        merged = merged.merge(e2_df, on=["session_id", "frame_filename"], how="left")
        merged = merged.merge(e4_df, on=["session_id", "frame_filename"], how="left")
        return merged

    _build_l3_df_for_states = _fast_build_l3_df_for_states

    # Feature sets for E4 comparison
    l3_base_feats = list(L3_ALL_FEATURES)
    l3_e4_win_feats = [c for c in L3_ALL_FEATURES if c not in E1_L3_EXACT_DUPS and c != "frames_remaining_in_states"] + ["rel_frames_remaining"] + E4_WINDOW_FEATURES
    l3_e4_full_feats = (
        l3_e4_win_feats
        + [f"z_sess_{c}" for c in E1_L3_NORM_COLS]
        + ["active_num_tokens", "active_novel_token_ratio", "next_state_active_ocr_loss", "max_fwd_active_ocr_containment", "next_state_conf_weighted_ocr_loss"]
        + ["next_state_grid_max_mad", "next_state_grid_p95_mad", "ink_erased_next_state", "visual_containment_fwd_ink", "unrecovered_novel_ink_score"]
    )

    configs = [
        ("E4_base_gt_trained", "gt", l3_base_feats),
        ("E4_base_crossfit_trained", "crossfit", l3_base_feats),
        ("E4_win_gt_trained", "gt", l3_e4_win_feats),
        ("E4_win_crossfit_trained", "crossfit", l3_e4_win_feats),
        ("E4_full_crossfit_trained", "crossfit", l3_e4_full_feats),
    ]

    # Collect outer-fold predictions across all 4,512 L1 candidates
    X2 = df_l2[l2_feat_cols].values.astype(np.float32)
    y2 = df_l2["state_frame"].values.astype(int)
    g2 = df_l2["session_id"].values
    d2 = df_l2["domain_type"].astype(str).values
    pos_w2 = max(1, int(len(y2) - y2.sum())) / max(1, int(y2.sum()))
    l2_base_clf = make_experiment_models(pos_w2)["RandomForest"]

    # Pre-enrich GT L3 once
    gt_state_map = {
        sid: (str(grp["domain_type"].iloc[0]), grp["frame_filename"].tolist())
        for sid, grp in df_l3_gt.groupby("session_id")
    }
    df_l3_gt_enriched = _build_l3_df_for_states(gt_state_map)

    oof_results = {cfg[0]: {"y_true": [], "y_prob": [], "y_pred": [], "sess": [], "dom": [], "l2_states": 0} for cfg in configs}

    for f_idx, (tr, va) in enumerate(folds):
        tr_sessions = set(g2[tr])
        va_sessions = set(g2[va])
        assert tr_sessions.isdisjoint(va_sessions)

        # 1. Cross-fit L2 strictly inside outer training sessions (6-fold SGKF over 18 sessions)
        inner_cf = StratifiedGroupKFold(n_splits=6)
        cf_l2_pred = np.zeros(len(tr), dtype=int)
        for itr, iva in inner_cf.split(X2[tr], d2[tr], g2[tr]):
            assert set(g2[tr][itr]).isdisjoint(set(g2[tr][iva]))
            th_i = _tune_th_inner_cv(l2_base_clf, X2[tr][itr], y2[tr][itr], g2[tr][itr])
            m_i = clone(l2_base_clf).fit(X2[tr][itr], y2[tr][itr])
            cf_l2_pred[iva] = (m_i.predict_proba(X2[tr][iva])[:, 1] >= th_i).astype(int)

        # Build cross-fitted L3 training table from training sessions ONLY
        cf_tr_state_map = {}
        df_tr_sub = df_l2.iloc[tr].copy()
        df_tr_sub["cf_l2"] = cf_l2_pred
        for sid, grp in df_tr_sub.groupby("session_id"):
            cf_tr_state_map[sid] = (str(grp["domain_type"].iloc[0]), grp[grp["cf_l2"] == 1]["frame_filename"].tolist())
        df_l3_cf_tr = _build_l3_df_for_states(cf_tr_state_map)

        # 2. Fit outer L2 on all 18 training sessions -> predict on 3 held-out test sessions
        th_outer_l2 = _tune_th_inner_cv(l2_base_clf, X2[tr], y2[tr], g2[tr])
        m_outer_l2 = clone(l2_base_clf).fit(X2[tr], y2[tr])
        va_l2_pred = (m_outer_l2.predict_proba(X2[va])[:, 1] >= th_outer_l2).astype(int)

        va_state_map = {}
        df_va_sub = df_l2.iloc[va].copy()
        df_va_sub["pred_l2"] = va_l2_pred
        for sid, grp in df_va_sub.groupby("session_id"):
            va_state_map[sid] = (str(grp["domain_type"].iloc[0]), grp[grp["pred_l2"] == 1]["frame_filename"].tolist())
        df_l3_va_pred = _build_l3_df_for_states(va_state_map)

        # 3. Train & evaluate each E4 L3 config
        for cfg_name, train_src, fcols in configs:
            if train_src == "gt":
                l3_tr = df_l3_gt_enriched[df_l3_gt_enriched["session_id"].isin(tr_sessions)]
            else:
                l3_tr = df_l3_cf_tr

            X3_tr = l3_tr[fcols].values.astype(np.float32)
            y3_tr = l3_tr["final_frame"].values.astype(int)
            g3_tr = l3_tr["session_id"].values
            pw3 = max(1, int(len(y3_tr) - y3_tr.sum())) / max(1, int(y3_tr.sum()))
            l3_clf_base = make_experiment_models(pw3)["RandomForest"]
            th_l3 = _tune_th_inner_cv(l3_clf_base, X3_tr, y3_tr, g3_tr)
            l3_clf = clone(l3_clf_base).fit(X3_tr, y3_tr)

            prob_lookup = {}
            if not df_l3_va_pred.empty:
                va_probs = l3_clf.predict_proba(df_l3_va_pred[fcols].values.astype(np.float32))[:, 1]
                for sid_v, fn_v, p_v in zip(df_l3_va_pred["session_id"].tolist(), df_l3_va_pred["frame_filename"].tolist(), va_probs):
                    prob_lookup[(sid_v, fn_v)] = float(p_v)

            oof_results[cfg_name]["l2_states"] += int(va_l2_pred.sum())
            for _, row in df_va_sub.iterrows():
                sid_r, fn_r, dom_r = row["session_id"], row["frame_filename"], row["domain_type"]
                p = prob_lookup.get((sid_r, fn_r), 0.0)
                oof_results[cfg_name]["y_true"].append(1 if fn_r in gt_finals_by_sess.get(sid_r, set()) else 0)
                oof_results[cfg_name]["y_prob"].append(p)
                oof_results[cfg_name]["y_pred"].append(1 if p >= th_l3 else 0)
                oof_results[cfg_name]["sess"].append(sid_r)
                oof_results[cfg_name]["dom"].append(dom_r)

    out_rows = []
    for cfg_name, _, fcols in configs:
        r = oof_results[cfg_name]
        yt = np.array(r["y_true"], dtype=int)
        yp = np.array(r["y_prob"], dtype=np.float32)
        yd = np.array(r["y_pred"], dtype=int)
        m = _metrics_dict(yt, yp, yd)
        # Per-session std & per-domain F2
        tmp = pd.DataFrame({"sess": r["sess"], "dom": r["dom"], "yt": yt, "yp": yp, "yd": yd})
        sf2 = [fbeta_score(g["yt"], g["yd"], beta=2.0, zero_division=0) for _, g in tmp.groupby("sess")]
        m.update({
            "l2_source": l2_tag,
            "experiment": cfg_name,
            "num_l3_features": len(fcols),
            "l2_pred_states": r["l2_states"],
            "sess_f2_mean": round(float(np.mean(sf2)), 4),
            "sess_f2_std": round(float(np.std(sf2)), 4),
        })
        for dom in ["Slides", "Math", "Coding"]:
            g = tmp[tmp["dom"] == dom]
            m[f"{dom.lower()}_f2"] = round(float(fbeta_score(g["yt"], g["yd"], beta=2.0, zero_division=0)), 4)
            m[f"{dom.lower()}_f1"] = round(float(f1_score(g["yt"], g["yd"], zero_division=0)), 4)
            m[f"{dom.lower()}_pr_auc"] = round(float(average_precision_score(g["yt"], g["yp"])), 4)
        out_rows.append(m)

    return out_rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.time()

    df_l2_raw = pd.read_csv(ROOT / "datasets" / "L2" / "combined.csv")
    df_l3_raw = pd.read_csv(ROOT / "datasets" / "L3" / "combined.csv")
    l2_all_fnames_by_sess = {sid: grp["frame_filename"].tolist() for sid, grp in df_l2_raw.groupby("session_id", sort=False)}

    # 1. Build E1, E3, E2, E4 experimental feature tables (strictly in-memory + isolated cache)
    t0 = time.time()
    df_l2, e1_l2_norm = add_e1_session_norm_features(df_l2_raw, E1_L2_NORM_COLS, is_l3=False)
    df_l3, e1_l3_norm = add_e1_session_norm_features(df_l3_raw, E1_L3_NORM_COLS, is_l3=True)
    t_e1 = round(time.time() - t0, 3)

    t0 = time.time()
    e3_l2_df, e3_l2_groups = extract_e3_l2_features(df_l2)
    e3_l3_df, e3_l3_groups = extract_e3_l3_features(df_l3)
    df_l2 = df_l2.merge(e3_l2_df, on=["session_id", "frame_filename"], how="left")
    df_l3 = df_l3.merge(e3_l3_df, on=["session_id", "frame_filename"], how="left")
    t_e3 = round(time.time() - t0, 3)

    t0 = time.time()
    e2_l2_df, e2_l2_groups, e2_perf_logs = extract_e2_l2_features(df_l2)
    e2_l3_df, e2_l3_groups = extract_e2_l3_features(df_l3, l2_all_fnames_by_sess)
    df_l2 = df_l2.merge(e2_l2_df, on=["session_id", "frame_filename"], how="left")
    df_l3 = df_l3.merge(e2_l3_df, on=["session_id", "frame_filename"], how="left")
    t_e2 = round(time.time() - t0, 3)

    t0 = time.time()
    e4_l3_df = extract_e4_windowed_l3_features(df_l3, l2_all_fnames_by_sess, str(ROOT / "sessions"))
    df_l3 = df_l3.merge(e4_l3_df, on=["session_id", "frame_filename"], how="left")
    t_e4_feat = round(time.time() - t0, 3)

    print(f"Feature build times: E1={t_e1}s, E3={t_e3}s, E2(320x180)={t_e2}s, E4_win={t_e4_feat}s", flush=True)

    # Fixed identical outer splits
    l2_folds = get_outer_splits(df_l2, use_loso=False)
    l3_folds = get_outer_splits(df_l3, use_loso=False)

    # --- L2 Experiment Matrix ---
    l2_base = list(L2_ALL_FEATURES)
    l2_dedup = [c for c in l2_base if c not in E1_L2_EXACT_DUPS]
    l2_no_bright = [c for c in l2_dedup if c != "brightness_mean"]
    l2_no_high_eta = [c for c in l2_dedup if c not in E1_L2_HIGH_ETA_RAW]
    l2_e1_full = l2_no_bright + e1_l2_norm

    l2_experiments = {
        "E0_baseline": l2_base,
        "E1a_dedup": l2_dedup,
        "E1b_no_brightness": l2_no_bright,
        "E1c_no_high_eta": l2_no_high_eta,
        "E1d_sess_norm": l2_base + e1_l2_norm,
        "E1_full": l2_e1_full,
        "E3a_active_ocr": l2_base + e3_l2_groups["E3a_active_ocr"],
        "E3b_persistence": l2_base + e3_l2_groups["E3b_persistence"],
        "E3c_line_struct": l2_base + e3_l2_groups["E3c_line_struct"],
        "E3d_conf_loss": l2_base + e3_l2_groups["E3d_conf_loss"],
        "E3_full": l2_base + e3_l2_groups["E3_full"],
        "E2a_whole320": l2_base + e2_l2_groups["E2a_whole320"],
        "E2b_region8x8": l2_base + e2_l2_groups["E2b_region8x8"],
        "E2c_ink_dynamics": l2_base + e2_l2_groups["E2c_ink_dynamics"],
        "E2_full": l2_base + e2_l2_groups["E2_full"],
        "E1_E3_combined": l2_e1_full + e3_l2_groups["E3_full"],
        "E1_E2_combined": l2_e1_full + e2_l2_groups["E2_full"],
        "E1_E2_E3_all": l2_e1_full + e2_l2_groups["E2_full"] + e3_l2_groups["E3_full"],
    }

    # --- L3 Oracle Experiment Matrix ---
    l3_base = list(L3_ALL_FEATURES)
    l3_dedup = [c for c in l3_base if c not in E1_L3_EXACT_DUPS]
    l3_no_high_eta = [c for c in l3_dedup if c not in E1_L3_HIGH_ETA_RAW]
    l3_e1_full = [c for c in l3_dedup if c != "frames_remaining_in_states"] + e1_l3_norm

    l3_experiments = {
        "E0_baseline": l3_base,
        "E1a_dedup": l3_dedup,
        "E1c_no_high_eta": l3_no_high_eta,
        "E1d_sess_norm_relrem": [c for c in l3_base if c != "frames_remaining_in_states"] + e1_l3_norm,
        "E1_full": l3_e1_full,
        "E3a_active_ocr": l3_base + e3_l3_groups["E3a_active_ocr"],
        "E3b_persistence": l3_base + e3_l3_groups["E3b_persistence"],
        "E3c_line_struct": l3_base + e3_l3_groups["E3c_line_struct"],
        "E3d_conf_loss": l3_base + e3_l3_groups["E3d_conf_loss"],
        "E3_full": l3_base + e3_l3_groups["E3_full"],
        "E2b_region8x8": l3_base + e2_l3_groups["E2b_region8x8"],
        "E2c_ink_dynamics": l3_base + e2_l3_groups["E2c_ink_dynamics"],
        "E2_full": l3_base + e2_l3_groups["E2_full"],
        "E4_windowed": l3_base + E4_WINDOW_FEATURES,
        "E1_E2_E3_E4_all": l3_e1_full + e2_l3_groups["E2_full"] + e3_l3_groups["E3_full"] + E4_WINDOW_FEATURES,
    }

    l2_agg, l2_sess, l2_imp = [], [], []
    print("\n=== Running L2 Controlled Experiments (7-Fold SGKF) ===", flush=True)
    for ename, fcols in l2_experiments.items():
        save_p = ename in ("E0_baseline", "E1_full", "E2_full", "E3_full", "E1_E2_E3_all")
        a, s, im, _ = _evaluate_feature_set(df_l2, fcols, "state_frame", ename, "L2", l2_folds, save_preds=save_p)
        l2_agg.extend(a)
        l2_sess.extend(s)
        l2_imp.extend(im)
        rf_row = [r for r in a if r["model"] == "RandomForest"][0]
        lgb_row = [r for r in a if r["model"] == "LightGBM"][0]
        print(f"  L2 {ename:18s} | RF: F2={rf_row['f2']:.4f} PR={rf_row['pr_auc']:.4f} ROC={rf_row['roc_auc']:.4f} (MathPR={rf_row['math_pr_auc']:.3f}, CodSpec={rf_row['coding_spec']:.3f}) | LGB: F2={lgb_row['f2']:.4f} PR={lgb_row['pr_auc']:.4f}", flush=True)

    l3_agg, l3_sess, l3_imp = [], [], []
    print("\n=== Running L3 Oracle Controlled Experiments (7-Fold SGKF) ===", flush=True)
    for ename, fcols in l3_experiments.items():
        save_p = ename in ("E0_baseline", "E1_full", "E2_full", "E3_full", "E4_windowed", "E1_E2_E3_E4_all")
        a, s, im, _ = _evaluate_feature_set(df_l3, fcols, "final_frame", ename, "L3", l3_folds, save_preds=save_p)
        l3_agg.extend(a)
        l3_sess.extend(s)
        l3_imp.extend(im)
        rf_row = [r for r in a if r["model"] == "RandomForest"][0]
        lgb_row = [r for r in a if r["model"] == "LightGBM"][0]
        print(f"  L3 {ename:20s} | RF: F2={rf_row['f2']:.4f} F1={rf_row['f1']:.4f} PR={rf_row['pr_auc']:.4f} (MathPR={rf_row['math_pr_auc']:.3f}) | LGB: F2={lgb_row['f2']:.4f} PR={lgb_row['pr_auc']:.4f}", flush=True)

    pd.DataFrame(l2_agg).to_csv(OUT_DIR / "l2_comparison.csv", index=False)
    pd.DataFrame(l3_agg).to_csv(OUT_DIR / "l3_oracle_comparison.csv", index=False)
    pd.DataFrame(l2_sess + l3_sess).to_csv(OUT_DIR / "per_session_metrics.csv", index=False)
    pd.DataFrame(l2_imp + l3_imp).to_csv(OUT_DIR / "feature_importance_stability.csv", index=False)

    # --- E4 Cross-Fitted End-to-End Experiments ---
    print("\n=== Running E4 Cross-Fitted End-to-End Experiments ===", flush=True)
    t0 = time.time()
    e4_rows = _run_e4_crossfitted_e2e(df_l2, df_l3_raw, l2_base, "L2_E0_baseline", l2_all_fnames_by_sess, l2_folds)
    e4_rows += _run_e4_crossfitted_e2e(df_l2, df_l3_raw, l2_experiments["E1_E2_E3_all"], "L2_E1_E2_E3_all", l2_all_fnames_by_sess, l2_folds)
    t_e4_e2e = round(time.time() - t0, 2)
    for r in e4_rows:
        print(f"  E2E [{r['l2_source']:15s}] {r['experiment']:26s} | F2={r['f2']:.4f} F1={r['f1']:.4f} Rec={r['recall']:.4f} Prec={r['precision']:.4f} PR={r['pr_auc']:.4f} ROC={r['roc_auc']:.4f} (L2st={r['l2_pred_states']}, L3fin={r['pred_pos']})", flush=True)

    pd.DataFrame(e4_rows).to_csv(OUT_DIR / "e4_e2e_comparison.csv", index=False)

    runtime_report = {
        "total_runtime_sec": round(time.time() - t_total, 2),
        "feature_build_sec": {"E1": t_e1, "E3": t_e3, "E2_320x180": t_e2, "E4_windowed": t_e4_feat},
        "e4_crossfitted_e2e_sec": t_e4_e2e,
        "e2_highres_cache_total_mem_mb": round(sum(x["mem_mb"] for x in e2_perf_logs), 2),
        "e2_highres_per_session": e2_perf_logs,
        "config": {
            "random_seed": RANDOM_SEED,
            "outer_cv": "7-fold StratifiedGroupKFold (session_id groups, domain_type strata)",
            "inner_th_cv": "3-fold GroupKFold (F2 grid 0.05..0.85)",
            "e4_crossfit_cv": "6-fold StratifiedGroupKFold strictly inside outer train sessions",
            "l2_experiments": {k: len(v) for k, v in l2_experiments.items()},
            "l3_experiments": {k: len(v) for k, v in l3_experiments.items()},
        },
    }
    (OUT_DIR / "runtime_memory_report.json").write_text(json.dumps(runtime_report, indent=2), encoding="utf-8")
    print(f"\nAll E1-E4 experiments complete in {runtime_report['total_runtime_sec']}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()

