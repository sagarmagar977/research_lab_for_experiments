"""
Fast, cache-in-RAM E4 Cross-Fitted End-to-End L3 Runner (zero disk reloads inside folds).
Strictly preserves 7-fold StratifiedGroupKFold outer splits and 6-fold inner cross-fitting.
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score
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
    E1_L2_NORM_COLS,
    E1_L3_EXACT_DUPS,
    E1_L3_NORM_COLS,
    _count_text_lines,
    _detect_static_chrome_tokens,
    _load_session_ocr_meta,
    add_e1_session_norm_features,
    extract_e3_l2_features,
)
from experiments.fe_e1_e4.features_e2_highres import (
    _grid_8x8_mad_stats,
    _ink_added_erased,
    _vertical_scroll_shift,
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
        "pred_pos": int(y_pred.sum()),
        "true_pos": int(y_true.sum()),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def main():
    t0 = time.time()
    df_l2_raw = pd.read_csv(ROOT / "datasets" / "L2" / "combined.csv")
    df_l3_gt = pd.read_csv(ROOT / "datasets" / "L3" / "combined.csv")
    l2_all_fnames_by_sess = {sid: grp["frame_filename"].tolist() for sid, grp in df_l2_raw.groupby("session_id", sort=False)}
    gt_finals_by_sess = {sid: set(grp[grp["final_frame"] == 1]["frame_filename"].tolist()) for sid, grp in df_l3_gt.groupby("session_id")}

    # Preload ALL 21 session caches ONCE into RAM
    print("Preloading all 21 session caches into RAM...", flush=True)
    sessions_root = str(ROOT / "sessions")
    mem_cache = {}
    hr_mem_mb = 0.0
    for sid, fns in l2_all_fnames_by_sess.items():
        c64 = build_or_load_session_frame_cache(f"{sessions_root}/{sid}", session_id=sid)
        hr, st_hr = build_or_load_highres_cache(sid, fns)
        hr_mem_mb += st_hr["mem_mb"]
        meta_map = _load_session_ocr_meta(sid)
        static_toks = _detect_static_chrome_tokens(list(meta_map.values()))
        # Downsample ink mask to 160x90 float32 for instant BLAS ink-overlap matrix
        ink_small = hr["ink"][:, ::2, ::2].reshape(len(fns), -1).astype(np.float32)
        mem_cache[sid] = {
            "c64": c64,
            "fn_to_idx": {f["frame_filename"]: i for i, f in enumerate(c64["frames"])},
            "hr": hr,
            "ink_small": ink_small,
            "static_toks": static_toks,
        }
    print(f"Preloaded in {time.time() - t0:.2f}s (HR RAM={hr_mem_mb:.1f} MB)", flush=True)

    # Build E1+E2+E3 L2 table once (uses cached HR)
    df_l2, e1_l2_norm = add_e1_session_norm_features(df_l2_raw, E1_L2_NORM_COLS, is_l3=False)
    e3_l2_df, e3_l2_groups = extract_e3_l2_features(df_l2)
    e2_l2_df, e2_l2_groups, e2_perf_logs = extract_e2_l2_features(df_l2)
    df_l2 = df_l2.merge(e3_l2_df, on=["session_id", "frame_filename"], how="left")
    df_l2 = df_l2.merge(e2_l2_df, on=["session_id", "frame_filename"], how="left")

    l2_base = list(L2_ALL_FEATURES)
    l2_e1_e2_e3 = [c for c in l2_base if c not in E1_L2_EXACT_DUPS and c != "brightness_mean"] + e1_l2_norm + e2_l2_groups["E2_full"] + e3_l2_groups["E3_full"]

    def build_l3_fast(state_map: Dict[str, Tuple[str, List[str]]]) -> pd.DataFrame:
        dfs = []
        for sid, (dom, fns) in state_map.items():
            if not fns:
                continue
            mc = mem_cache[sid]
            c64 = mc["c64"]
            fn_to_idx = mc["fn_to_idx"]
            state_set = set(fns)
            idxs = [i for i, f in enumerate(c64["frames"]) if f["frame_filename"] in state_set]
            m = len(idxs)
            if m == 0:
                continue

            frames_sel = [c64["frames"][i] for i in idxs]
            # Vectorized 64x36 SSIM matrix
            vecs = c64["thumbs_gray"][idxs].reshape(m, -1).astype(np.float32)
            mu = vecs.mean(axis=1, keepdims=True)
            xc = vecs - mu
            var = (xc * xc).mean(axis=1, keepdims=True)
            cov = (xc @ xc.T) / vecs.shape[1]
            c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
            sim_mat = np.clip(((2.0 * (mu @ mu.T) + c1) * (2.0 * cov + c2)) / np.maximum((mu * mu + (mu * mu).T + c1) * (var + var.T + c2), 1e-6), 0.0, 1.0)
            np.fill_diagonal(sim_mat, 1.0)

            # Vectorized 160x90 ink overlap matrix
            inks = mc["ink_small"][idxs]
            ink_sums = np.maximum(1.0, inks.sum(axis=1))
            ink_inter = inks @ inks.T  # (m, m)

            hr_norm = mc["hr"]["norm"][idxs]
            hr_ink = mc["hr"]["ink"][idxs]
            static_toks = mc["static_toks"]
            gt_f = gt_finals_by_sess.get(sid, set())

            tok_sets = [set(f.get("tokens", [])) for f in frames_sel]
            act_sets = [t - static_toks for t in tok_sets]
            cell_sets = [set(tuple(c) for c in f.get("spatial_cells", [])) for f in frames_sel]
            ts = np.array([float(f["timestamp_sec"]) for f in frames_sel])

            # Suffix union for unrecovered novel ink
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

                # Windowed 5s / 10s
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
                    # E3/E2/E4 additions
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

    # Prebuild GT L3 enriched table once
    gt_state_map = {sid: (str(grp["domain_type"].iloc[0]), grp["frame_filename"].tolist()) for sid, grp in df_l3_gt.groupby("session_id")}
    df_l3_gt_enr = build_l3_fast(gt_state_map)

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

    l2_folds = get_outer_splits(df_l2, use_loso=False)
    all_e4_rows = []

    for l2_tag, l2_cols in [("L2_E0_baseline", l2_base), ("L2_E1_E2_E3_all", l2_e1_e2_e3)]:
        t_src = time.time()
        X2 = df_l2[l2_cols].values.astype(np.float32)
        y2 = df_l2["state_frame"].values.astype(int)
        g2 = df_l2["session_id"].values
        d2 = df_l2["domain_type"].astype(str).values
        pos_w2 = max(1, int(len(y2) - y2.sum())) / max(1, int(y2.sum()))
        l2_clf_base = make_experiment_models(pos_w2)["RandomForest"]

        oof_res = {cfg[0]: {"y_true": [], "y_prob": [], "y_pred": [], "sess": [], "dom": [], "l2_states": 0} for cfg in configs}

        for f_idx, (tr, va) in enumerate(l2_folds):
            tr_sessions, va_sessions = set(g2[tr]), set(g2[va])
            assert tr_sessions.isdisjoint(va_sessions)

            # Inner 6-fold cross-fit strictly inside outer training sessions
            inner_cf = StratifiedGroupKFold(n_splits=6)
            cf_l2_pred = np.zeros(len(tr), dtype=int)
            for itr, iva in inner_cf.split(X2[tr], d2[tr], g2[tr]):
                assert set(g2[tr][itr]).isdisjoint(set(g2[tr][iva]))
                th_i = _tune_th_inner_cv(l2_clf_base, X2[tr][itr], y2[tr][itr], g2[tr][itr])
                m_i = clone(l2_clf_base).fit(X2[tr][itr], y2[tr][itr])
                cf_l2_pred[iva] = (m_i.predict_proba(X2[tr][iva])[:, 1] >= th_i).astype(int)

            df_tr_sub = df_l2.iloc[tr].copy()
            df_tr_sub["cf_l2"] = cf_l2_pred
            cf_tr_map = {sid: (str(grp["domain_type"].iloc[0]), grp[grp["cf_l2"] == 1]["frame_filename"].tolist()) for sid, grp in df_tr_sub.groupby("session_id")}
            df_l3_cf_tr = build_l3_fast(cf_tr_map)

            # Outer L2 fit -> predict on held-out test sessions
            th_out_l2 = _tune_th_inner_cv(l2_clf_base, X2[tr], y2[tr], g2[tr])
            m_out_l2 = clone(l2_clf_base).fit(X2[tr], y2[tr])
            va_l2_pred = (m_out_l2.predict_proba(X2[va])[:, 1] >= th_out_l2).astype(int)

            df_va_sub = df_l2.iloc[va].copy()
            df_va_sub["pred_l2"] = va_l2_pred
            va_map = {sid: (str(grp["domain_type"].iloc[0]), grp[grp["pred_l2"] == 1]["frame_filename"].tolist()) for sid, grp in df_va_sub.groupby("session_id")}
            df_l3_va_pred = build_l3_fast(va_map)

            for cfg_name, src_type, fcols in configs:
                l3_tr = df_l3_gt_enr[df_l3_gt_enr["session_id"].isin(tr_sessions)] if src_type == "gt" else df_l3_cf_tr
                X3_tr = l3_tr[fcols].values.astype(np.float32)
                y3_tr = l3_tr["final_frame"].values.astype(int)
                g3_tr = l3_tr["session_id"].values
                pw3 = max(1, int(len(y3_tr) - y3_tr.sum())) / max(1, int(y3_tr.sum()))
                l3_clf_base = make_experiment_models(pw3)["RandomForest"]
                th_l3 = _tune_th_inner_cv(l3_clf_base, X3_tr, y3_tr, g3_tr)
                l3_clf = clone(l3_clf_base).fit(X3_tr, y3_tr)

                prob_lk = {}
                if not df_l3_va_pred.empty:
                    vp = l3_clf.predict_proba(df_l3_va_pred[fcols].values.astype(np.float32))[:, 1]
                    for sv, fv, pv in zip(df_l3_va_pred["session_id"].tolist(), df_l3_va_pred["frame_filename"].tolist(), vp):
                        prob_lk[(sv, fv)] = float(pv)

                oof_res[cfg_name]["l2_states"] += int(va_l2_pred.sum())
                for _, row in df_va_sub.iterrows():
                    sr, fr, dr = row["session_id"], row["frame_filename"], row["domain_type"]
                    p = prob_lk.get((sr, fr), 0.0)
                    oof_res[cfg_name]["y_true"].append(1 if fr in gt_finals_by_sess.get(sr, set()) else 0)
                    oof_res[cfg_name]["y_prob"].append(p)
                    oof_res[cfg_name]["y_pred"].append(1 if p >= th_l3 else 0)
                    oof_res[cfg_name]["sess"].append(sr)
                    oof_res[cfg_name]["dom"].append(dr)

            print(f"  [{l2_tag}] Fold {f_idx + 1}/7 complete ({time.time() - t_src:.1f}s)", flush=True)

        for cfg_name, _, fcols in configs:
            r = oof_res[cfg_name]
            yt, yp, yd = np.array(r["y_true"], dtype=int), np.array(r["y_prob"], dtype=np.float32), np.array(r["y_pred"], dtype=int)
            m = _metrics_dict(yt, yp, yd)
            tmp = pd.DataFrame({"sess": r["sess"], "dom": r["dom"], "yt": yt, "yp": yp, "yd": yd})
            sf2 = [fbeta_score(g["yt"], g["yd"], beta=2.0, zero_division=0) for _, g in tmp.groupby("sess")]
            m.update({
                "l2_source": l2_tag, "experiment": cfg_name, "num_l3_features": len(fcols),
                "l2_pred_states": r["l2_states"],
                "sess_f2_mean": round(float(np.mean(sf2)), 4), "sess_f2_std": round(float(np.std(sf2)), 4),
            })
            for dom in ["Slides", "Math", "Coding"]:
                g = tmp[tmp["dom"] == dom]
                m[f"{dom.lower()}_f2"] = round(float(fbeta_score(g["yt"], g["yd"], beta=2.0, zero_division=0)), 4)
                m[f"{dom.lower()}_f1"] = round(float(f1_score(g["yt"], g["yd"], zero_division=0)), 4)
                m[f"{dom.lower()}_pr_auc"] = round(float(average_precision_score(g["yt"], g["yp"])), 4)
            all_e4_rows.append(m)
            print(f"  RESULT [{l2_tag:15s}] {cfg_name:26s} | F2={m['f2']:.4f} F1={m['f1']:.4f} Rec={m['recall']:.4f} Prec={m['precision']:.4f} PR={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} (L3fin={m['pred_pos']})", flush=True)

    pd.DataFrame(all_e4_rows).to_csv(OUT_DIR / "e4_e2e_comparison.csv", index=False)
    runtime_report = {
        "e4_total_sec": round(time.time() - t0, 2),
        "e2_highres_cache_total_mem_mb": round(hr_mem_mb, 2),
        "e2_highres_per_session": e2_perf_logs,
        "random_seed": RANDOM_SEED,
        "outer_cv": "7-fold StratifiedGroupKFold",
        "inner_th_cv": "3-fold GroupKFold",
        "e4_crossfit_cv": "6-fold StratifiedGroupKFold strictly inside outer train sessions",
    }
    (OUT_DIR / "runtime_memory_report.json").write_text(json.dumps(runtime_report, indent=2), encoding="utf-8")
    print(f"\nE4 complete in {runtime_report['e4_total_sec']}s. Saved to {OUT_DIR / 'e4_e2e_comparison.csv'}")


if __name__ == "__main__":
    main()

