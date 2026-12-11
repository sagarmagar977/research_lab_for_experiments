"""
Phase 5: Mandatory Cross-Fitted End-to-End (L1 -> L2 -> L3) Validation.

Strictly isolated under `experiments/l2_root_cause/`.
Asserts exact Configuration C reproduction for A0_E0_Baseline:
  TP=305, FP=668, FN=89, TN=3450 (E2E F2=0.5983).
Evaluates A0_E0_Baseline + top 5 L2 candidates from Phase 4 using:
  - Identical 7-fold StratifiedGroupKFold outer splits
  - 6-fold StratifiedGroupKFold inner cross-fitting of each candidate L2 model/threshold rule
  - Dynamic 51-feature L3 construction on both cross-fitted training L2 predictions and held-out predicted L2 stream
  - Inner 3-fold GroupKFold L3 F2 threshold tuning without outer-test leakage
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

ROOT = Path(r"z:\reboot thesis\candidate frame selction lab")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.fe_e1_e4.config import (
    N_INNER_TH_SPLITS,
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
from modules.features.l3_extractor import L3_ALL_FEATURES
from modules.features.pairwise_utils import compute_ocr_containment, compute_set_jaccard_dist

OUT_DIR = ROOT / "experiments" / "l2_root_cause"


def _best_fbeta_th(y_true: np.ndarray, y_prob: np.ndarray, beta: float = 2.0) -> float:
    best_th, best_s = 0.5, -1.0
    for th in THRESHOLD_GRID:
        s = fbeta_score(y_true, (y_prob >= th).astype(int), beta=beta, zero_division=0)
        if s > best_s:
            best_s, best_th = s, float(th)
    return best_th


def _tune_th_inner_cv(base_clf, X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, beta: float = 2.0) -> float:
    n_splits = min(N_INNER_TH_SPLITS, len(np.unique(g_tr)))
    if n_splits < 2:
        return 0.5
    inner_cv = GroupKFold(n_splits=n_splits)
    inner_oof = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in inner_cv.split(X_tr, y_tr, g_tr):
        assert set(g_tr[itr]).isdisjoint(set(g_tr[iva]))
        m = clone(base_clf).fit(X_tr[itr], y_tr[itr])
        inner_oof[iva] = m.predict_proba(X_tr[iva])[:, 1]
    return _best_fbeta_th(y_tr, inner_oof, beta=beta)


def _fit_predict_l2(
    mode: str,
    dom_betas: Dict[str, float],
    base_rf,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    d_tr: np.ndarray,
    X_va: np.ndarray,
    d_va: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit an L2 candidate (unified / domain_th / sep_rf) strictly on X_tr and predict on X_va."""
    assert set(g_tr).isdisjoint(set())  # placeholder; caller checks session disjointness
    if mode == "unified":
        th = _tune_th_inner_cv(base_rf, X_tr, y_tr, g_tr, beta=2.0)
        m = clone(base_rf).fit(X_tr, y_tr)
        probs = m.predict_proba(X_va)[:, 1]
        preds = (probs >= th).astype(np.int64)
        return probs, preds

    if mode == "domain_th":
        n_splits = min(N_INNER_TH_SPLITS, len(np.unique(g_tr)))
        inner_cv = GroupKFold(n_splits=n_splits)
        inner_oof = np.zeros(len(y_tr), dtype=np.float64)
        for itr, iva in inner_cv.split(X_tr, y_tr, g_tr):
            assert set(g_tr[itr]).isdisjoint(set(g_tr[iva]))
            m_in = clone(base_rf).fit(X_tr[itr], y_tr[itr])
            inner_oof[iva] = m_in.predict_proba(X_tr[iva])[:, 1]
        dom_ths = {
            dn: _best_fbeta_th(y_tr[d_tr == dn], inner_oof[d_tr == dn], beta=beta)
            for dn, beta in dom_betas.items()
        }
        m = clone(base_rf).fit(X_tr, y_tr)
        probs = m.predict_proba(X_va)[:, 1]
        preds = np.array([int(probs[i] >= dom_ths[d_va[i]]) for i in range(len(X_va))], dtype=np.int64)
        return probs, preds

    if mode == "sep_rf":
        probs = np.zeros(len(X_va), dtype=np.float64)
        preds = np.zeros(len(X_va), dtype=np.int64)
        for dn, beta in dom_betas.items():
            tr_mask = d_tr == dn
            va_mask = d_va == dn
            if not np.any(va_mask):
                continue
            th_d = _tune_th_inner_cv(base_rf, X_tr[tr_mask], y_tr[tr_mask], g_tr[tr_mask], beta=beta)
            m_d = clone(base_rf).fit(X_tr[tr_mask], y_tr[tr_mask])
            p_d = m_d.predict_proba(X_va[va_mask])[:, 1]
            probs[va_mask] = p_d
            preds[va_mask] = (p_d >= th_d).astype(np.int64)
        return probs, preds

    raise ValueError(f"Unknown mode: {mode}")


def _compute_e2e_metrics(
    y_gt_final: np.ndarray,
    y_e2e_prob: np.ndarray,
    y_e2e_pred: np.ndarray,
    y_gt_l2: np.ndarray,
    y_pred_l2: np.ndarray,
) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_gt_final, y_e2e_pred, labels=[0, 1]).ravel()
    prec = float(precision_score(y_gt_final, y_e2e_pred, zero_division=0))
    rec = float(recall_score(y_gt_final, y_e2e_pred, zero_division=0))
    spec = float(tn / max(1, tn + fp))
    f1 = float(f1_score(y_gt_final, y_e2e_pred, zero_division=0))
    f2 = float(fbeta_score(y_gt_final, y_e2e_pred, beta=2.0, zero_division=0))
    pr_auc = float(average_precision_score(y_gt_final, y_e2e_prob)) if len(np.unique(y_gt_final)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_gt_final, y_e2e_prob)) if len(np.unique(y_gt_final)) > 1 else 0.0

    l2_prec = float(precision_score(y_gt_l2, y_pred_l2, zero_division=0))
    l2_rec = float(recall_score(y_gt_l2, y_pred_l2, zero_division=0))
    tot_finals = int(y_gt_final.sum())
    ret_finals = int(((y_gt_final == 1) & (y_pred_l2 == 1)).sum())
    lost_finals = int(((y_gt_final == 1) & (y_pred_l2 == 0)).sum())
    cond_l3_rec = float(tp / max(1, ret_finals))

    return {
        "n": int(len(y_gt_final)),
        "pred_l2_pos": int(y_pred_l2.sum()),
        "l2_Precision": l2_prec,
        "l2_Recall": l2_rec,
        "gt_l3_total": tot_finals,
        "gt_l3_retained": ret_finals,
        "lost_l3_finals": lost_finals,
        "l3_retention_rate": float(ret_finals / max(1, tot_finals)),
        "cond_l3_Recall": cond_l3_rec,
        "pred_pos": int(y_e2e_pred.sum()),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Precision": prec,
        "Recall": rec,
        "Specificity": spec,
        "F1": f1,
        "F2": f2,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,
    }


def main() -> None:
    t0 = time.time()
    df_l2 = pd.read_csv(OUT_DIR / "phase3_l2_exp_features_4512.csv")
    df_l3_gt = pd.read_csv(ROOT / "datasets" / "L3" / "combined.csv")
    assert len(df_l2) == 4512
    assert len(df_l3_gt) == 1106

    manifest = json.loads((OUT_DIR / "phase3_feature_manifest.json").read_text(encoding="utf-8"))
    e0_cols = manifest["e0_features_47"]
    b0_cols = manifest["b0_clean_52"]
    f1 = manifest["F1_Temporal_Settling"]
    f2 = manifest["F2_Content_AddDel_Broll"]
    f3 = manifest["F3_Coding_Active_Settling"]
    f4 = manifest["F4_MathSlide_Region_320"]
    c3_cols = b0_cols + f1 + f2 + f3 + f4

    l3_full_cols = (
        [c for c in L3_ALL_FEATURES if c not in E1_L3_EXACT_DUPS and c != "frames_remaining_in_states"]
        + ["rel_frames_remaining"]
        + E4_WINDOW_FEATURES
        + [f"z_sess_{c}" for c in E1_L3_NORM_COLS]
        + ["active_num_tokens", "active_novel_token_ratio", "next_state_active_ocr_loss", "max_fwd_active_ocr_containment", "next_state_conf_weighted_ocr_loss"]
        + ["next_state_grid_max_mad", "next_state_grid_p95_mad", "ink_erased_next_state", "visual_containment_fwd_ink", "unrecovered_novel_ink_score"]
    )
    assert len(l3_full_cols) == 51

    l2_all_fnames_by_sess = {sid: grp["frame_filename"].tolist() for sid, grp in df_l2.groupby("session_id", sort=False)}
    gt_finals_by_sess = {sid: set(grp[grp["final_frame"] == 1]["frame_filename"].tolist()) for sid, grp in df_l3_gt.groupby("session_id")}

    df_l2["gt_final"] = [
        1 if fn in gt_finals_by_sess.get(sid, set()) else 0
        for sid, fn in zip(df_l2["session_id"].tolist(), df_l2["frame_filename"].tolist())
    ]

    # Preload read-only caches once
    sessions_root = str(ROOT / "sessions")
    mem_cache = {}
    for sid, fns in l2_all_fnames_by_sess.items():
        c64 = build_or_load_session_frame_cache(f"{sessions_root}/{sid}", session_id=sid, force_recompute=False)
        hr, st_hr = build_or_load_highres_cache(sid, fns)
        assert st_hr["cache_hit"], f"Highres cache miss for {sid}"
        meta_map = _load_session_ocr_meta(sid)
        static_toks = _detect_static_chrome_tokens(list(meta_map.values()))
        ink_small = hr["ink"][:, ::2, ::2].reshape(len(fns), -1).astype(np.float32)
        mem_cache[sid] = {"c64": c64, "hr": hr, "ink_small": ink_small, "static_toks": static_toks}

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

    folds = get_outer_splits(df_l2, use_loso=False)
    y2 = df_l2["state_frame"].to_numpy(dtype=np.int64)
    g2 = df_l2["session_id"].to_numpy()
    d2 = df_l2["domain_type"].astype(str).to_numpy()
    gt_final = df_l2["gt_final"].to_numpy(dtype=np.int64)
    pos_w2 = max(1, int(len(y2) - y2.sum())) / max(1, int(y2.sum()))
    l2_clf_base = make_experiment_models(pos_w2)["RandomForest"]

    e2e_configs = [
        ("A0_E0_Baseline", "unified", e0_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("C3_Clean_All_F1_F4", "unified", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("D1_C3_DomainTh_F2", "domain_th", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("D2_C3_DomainTh_CodingF15", "domain_th", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 1.5}),
        ("D4_SepDomainRF_F2", "sep_rf", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("D5_SepDomainRF_CodingF15", "sep_rf", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 1.5}),
    ]

    comp_path = OUT_DIR / "phase5_e2e_comparison.csv"
    dom_path = OUT_DIR / "phase5_e2e_per_domain.csv"
    fold_path = OUT_DIR / "phase5_e2e_fold_metrics.csv"

    comp_rows = pd.read_csv(comp_path).to_dict("records") if comp_path.is_file() else []
    dom_rows = pd.read_csv(dom_path).to_dict("records") if dom_path.is_file() else []
    fold_rows = pd.read_csv(fold_path).to_dict("records") if fold_path.is_file() else []
    done_configs = {r["config"] for r in comp_rows}
    best_f2_seen = max((float(r["F2"]) for r in comp_rows), default=-1.0)

    for name, mode, cols, dom_betas in e2e_configs:
        if name in done_configs:
            print(f"[E2E {name}] Already checkpointed, skipping.", flush=True)
            continue
        t_cfg = time.time()
        X2 = df_l2[cols].to_numpy(dtype=np.float32)

        e2e_prob = np.zeros(len(df_l2), dtype=np.float64)
        e2e_pred = np.zeros(len(df_l2), dtype=np.int64)
        l2_oof_pred = np.zeros(len(df_l2), dtype=np.int64)
        l2_oof_prob = np.zeros(len(df_l2), dtype=np.float64)

        for f_idx, (tr, va) in enumerate(folds):
            assert set(g2[tr]).isdisjoint(set(g2[va]))

            # 6-fold inner cross-fitting of L2 inside outer training fold
            inner_cf = StratifiedGroupKFold(n_splits=6)
            cf_l2 = np.zeros(len(tr), dtype=np.int64)
            for itr, iva in inner_cf.split(X2[tr], d2[tr], g2[tr]):
                assert set(g2[tr][itr]).isdisjoint(set(g2[tr][iva]))
                _, cf_preds_iva = _fit_predict_l2(
                    mode, dom_betas, l2_clf_base,
                    X2[tr][itr], y2[tr][itr], g2[tr][itr], d2[tr][itr],
                    X2[tr][iva], d2[tr][iva],
                )
                cf_l2[iva] = cf_preds_iva

            # Outer L2 fit -> held-out test predictions
            va_l2_prob, va_l2_pred = _fit_predict_l2(
                mode, dom_betas, l2_clf_base,
                X2[tr], y2[tr], g2[tr], d2[tr],
                X2[va], d2[va],
            )
            l2_oof_prob[va] = va_l2_prob
            l2_oof_pred[va] = va_l2_pred

            def _make_state_map(sub_df, pred_arr):
                tmp = sub_df[["session_id", "domain_type", "frame_filename"]].copy()
                tmp["_p"] = pred_arr
                return {sid: (str(grp["domain_type"].iloc[0]), grp[grp["_p"] == 1]["frame_filename"].tolist()) for sid, grp in tmp.groupby("session_id")}

            df_tr_sub = df_l2.iloc[tr]
            df_va_sub = df_l2.iloc[va]

            df_l3_tr = build_l3_fast(_make_state_map(df_tr_sub, cf_l2))
            df_l3_va = build_l3_fast(_make_state_map(df_va_sub, va_l2_pred))

            X3_tr = df_l3_tr[l3_full_cols].to_numpy(dtype=np.float32)
            y3_tr = df_l3_tr["final_frame"].to_numpy(dtype=np.int64)
            g3_tr = df_l3_tr["session_id"].to_numpy()
            pw3 = max(1, int(len(y3_tr) - y3_tr.sum())) / max(1, int(y3_tr.sum()))
            l3_clf_base = make_experiment_models(pw3)["RandomForest"]
            th_l3 = _tune_th_inner_cv(l3_clf_base, X3_tr, y3_tr, g3_tr, beta=2.0)
            l3_clf = clone(l3_clf_base).fit(X3_tr, y3_tr)

            if len(df_l3_va) > 0:
                va_l3_probs = l3_clf.predict_proba(df_l3_va[l3_full_cols].to_numpy(dtype=np.float32))[:, 1]
                prob_map = {
                    (sid, fn): float(p)
                    for sid, fn, p in zip(df_l3_va["session_id"].tolist(), df_l3_va["frame_filename"].tolist(), va_l3_probs.tolist())
                }
            else:
                prob_map = {}

            for local_i, row_idx in enumerate(va):
                if va_l2_pred[local_i] == 1:
                    key = (df_l2.iloc[row_idx]["session_id"], df_l2.iloc[row_idx]["frame_filename"])
                    p3 = prob_map.get(key, 0.0)
                    e2e_prob[row_idx] = p3
                    e2e_pred[row_idx] = int(p3 >= th_l3)

            fm = _compute_e2e_metrics(gt_final[va], e2e_prob[va], e2e_pred[va], y2[va], l2_oof_pred[va])
            fm["config"] = name
            fm["fold"] = f_idx + 1
            fm["th_l3"] = th_l3
            fold_rows.append(fm)

        agg = _compute_e2e_metrics(gt_final, e2e_prob, e2e_pred, y2, l2_oof_pred)
        if name == "A0_E0_Baseline":
            assert agg["TP"] == 305 and agg["FP"] == 668 and agg["FN"] == 89 and agg["TN"] == 3450, f"Config C mismatch: {agg}"

        df_f = pd.DataFrame([r for r in fold_rows if r["config"] == name])
        comp_rows.append({
            "config": name,
            "mode": mode,
            **agg,
            "fold_F2_mean": float(df_f["F2"].mean()),
            "fold_F2_std": float(df_f["F2"].std(ddof=1)),
            "fold_Prec_mean": float(df_f["Precision"].mean()),
            "fold_Prec_std": float(df_f["Precision"].std(ddof=1)),
            "fold_Rec_mean": float(df_f["Recall"].mean()),
            "fold_Rec_std": float(df_f["Recall"].std(ddof=1)),
            "runtime_sec": round(time.time() - t_cfg, 2),
        })

        print(
            f"[E2E {name}] L2_Prec={agg['l2_Precision']:.4f} L2_Rec={agg['l2_Recall']:.4f} lost_L3={agg['lost_l3_finals']} "
            f"cond_L3_Rec={agg['cond_l3_Recall']:.4f} | E2E Prec={agg['Precision']:.4f} Rec={agg['Recall']:.4f} "
            f"F1={agg['F1']:.4f} F2={agg['F2']:.4f} TP={agg['TP']} FP={agg['FP']} FN={agg['FN']} ({time.time()-t_cfg:.1f}s)",
            flush=True,
        )

        for d_name, grp in df_l2.groupby("domain_type", sort=False):
            idx = grp.index.to_numpy()
            dm = _compute_e2e_metrics(gt_final[idx], e2e_prob[idx], e2e_pred[idx], y2[idx], l2_oof_pred[idx])
            dm["config"] = name
            dm["domain_type"] = d_name
            dom_rows.append(dm)

        if agg["F2"] > best_f2_seen:
            best_f2_seen = agg["F2"]
            oof_df = df_l2[["session_id", "domain_type", "frame_id", "frame_filename", "timestamp_sec", "chronological_idx", "state_frame", "gt_final"]].copy()
            oof_df["best_config"] = name
            oof_df["pred_l2_prob"] = l2_oof_prob
            oof_df["pred_l2_state"] = l2_oof_pred
            oof_df["pred_e2e_prob"] = e2e_prob
            oof_df["pred_e2e_final"] = e2e_pred
            oof_df.to_csv(OUT_DIR / "phase5_best_e2e_oof_4512.csv", index=False)

        pd.DataFrame(comp_rows).to_csv(comp_path, index=False)
        pd.DataFrame(dom_rows).to_csv(dom_path, index=False)
        pd.DataFrame(fold_rows).to_csv(fold_path, index=False)

    print(f"Step 5 complete in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()

