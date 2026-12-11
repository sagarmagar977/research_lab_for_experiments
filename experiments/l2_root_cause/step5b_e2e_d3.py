"""
Phase 5b: Cross-Fitted End-to-End Validation for D3_C3_DomainTh_CodingF125.

Appends D3 results to:
  - `phase5_e2e_comparison.csv`
  - `phase5_e2e_per_domain.csv`
  - `phase5_e2e_fold_metrics.csv`
Updates `phase5_best_e2e_oof_4512.csv` only if D3 achieves higher E2E F2.
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(r"z:\reboot thesis\candidate frame selction lab")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.fe_e1_e4.config import get_outer_splits, make_experiment_models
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
from experiments.l2_root_cause.step5_e2e_validation import (
    _compute_e2e_metrics,
    _fit_predict_l2,
    _tune_th_inner_cv,
)
from modules.features.frame_cache import build_or_load_session_frame_cache
from modules.features.l3_extractor import L3_ALL_FEATURES
from modules.features.pairwise_utils import compute_ocr_containment, compute_set_jaccard_dist

OUT_DIR = ROOT / "experiments" / "l2_root_cause"


def main() -> None:
    t0 = time.time()
    df_l2 = pd.read_csv(OUT_DIR / "phase3_l2_exp_features_4512.csv")
    df_l3_gt = pd.read_csv(ROOT / "datasets" / "L3" / "combined.csv")
    manifest = json.loads((OUT_DIR / "phase3_feature_manifest.json").read_text(encoding="utf-8"))
    c3_cols = (
        manifest["b0_clean_52"]
        + manifest["F1_Temporal_Settling"]
        + manifest["F2_Content_AddDel_Broll"]
        + manifest["F3_Coding_Active_Settling"]
        + manifest["F4_MathSlide_Region_320"]
    )
    l3_full_cols = (
        [c for c in L3_ALL_FEATURES if c not in E1_L3_EXACT_DUPS and c != "frames_remaining_in_states"]
        + ["rel_frames_remaining"]
        + E4_WINDOW_FEATURES
        + [f"z_sess_{c}" for c in E1_L3_NORM_COLS]
        + ["active_num_tokens", "active_novel_token_ratio", "next_state_active_ocr_loss", "max_fwd_active_ocr_containment", "next_state_conf_weighted_ocr_loss"]
        + ["next_state_grid_max_mad", "next_state_grid_p95_mad", "ink_erased_next_state", "visual_containment_fwd_ink", "unrecovered_novel_ink_score"]
    )

    l2_all_fnames_by_sess = {sid: grp["frame_filename"].tolist() for sid, grp in df_l2.groupby("session_id", sort=False)}
    gt_finals_by_sess = {sid: set(grp[grp["final_frame"] == 1]["frame_filename"].tolist()) for sid, grp in df_l3_gt.groupby("session_id")}
    df_l2["gt_final"] = [
        1 if fn in gt_finals_by_sess.get(sid, set()) else 0
        for sid, fn in zip(df_l2["session_id"].tolist(), df_l2["frame_filename"].tolist())
    ]

    sessions_root = str(ROOT / "sessions")
    mem_cache = {}
    for sid, fns in l2_all_fnames_by_sess.items():
        c64 = build_or_load_session_frame_cache(f"{sessions_root}/{sid}", session_id=sid, force_recompute=False)
        hr, st_hr = build_or_load_highres_cache(sid, fns)
        assert st_hr["cache_hit"]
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
        out = pd.concat(dfs, ignore_index=True)
        out, _ = add_e1_session_norm_features(out, E1_L3_NORM_COLS, is_l3=True)
        return out

    name = "D3_C3_DomainTh_CodingF125"
    mode = "domain_th"
    dom_betas = {"Slides": 2.0, "Math": 2.0, "Coding": 1.25}

    folds = get_outer_splits(df_l2, use_loso=False)
    X2 = df_l2[c3_cols].to_numpy(dtype=np.float32)
    y2 = df_l2["state_frame"].to_numpy(dtype=np.int64)
    g2 = df_l2["session_id"].to_numpy()
    d2 = df_l2["domain_type"].astype(str).to_numpy()
    gt_final = df_l2["gt_final"].to_numpy(dtype=np.int64)
    pos_w2 = max(1, int(len(y2) - y2.sum())) / max(1, int(y2.sum()))
    l2_clf_base = make_experiment_models(pos_w2)["RandomForest"]

    e2e_prob = np.zeros(len(df_l2), dtype=np.float64)
    e2e_pred = np.zeros(len(df_l2), dtype=np.int64)
    l2_oof_pred = np.zeros(len(df_l2), dtype=np.int64)
    l2_oof_prob = np.zeros(len(df_l2), dtype=np.float64)
    fold_rows = []

    for f_idx, (tr, va) in enumerate(folds):
        assert set(g2[tr]).isdisjoint(set(g2[va]))
        inner_cf = StratifiedGroupKFold(n_splits=6)
        cf_l2 = np.zeros(len(tr), dtype=np.int64)
        for itr, iva in inner_cf.split(X2[tr], d2[tr], g2[tr]):
            assert set(g2[tr][itr]).isdisjoint(set(g2[tr][iva]))
            _, cf_preds_iva = _fit_predict_l2(mode, dom_betas, l2_clf_base, X2[tr][itr], y2[tr][itr], g2[tr][itr], d2[tr][itr], X2[tr][iva], d2[tr][iva])
            cf_l2[iva] = cf_preds_iva

        va_l2_prob, va_l2_pred = _fit_predict_l2(mode, dom_betas, l2_clf_base, X2[tr], y2[tr], g2[tr], d2[tr], X2[va], d2[va])
        l2_oof_prob[va] = va_l2_prob
        l2_oof_pred[va] = va_l2_pred

        def _make_state_map(sub_df, pred_arr):
            tmp = sub_df[["session_id", "domain_type", "frame_filename"]].copy()
            tmp["_p"] = pred_arr
            return {sid: (str(grp["domain_type"].iloc[0]), grp[grp["_p"] == 1]["frame_filename"].tolist()) for sid, grp in tmp.groupby("session_id")}

        df_l3_tr = build_l3_fast(_make_state_map(df_l2.iloc[tr], cf_l2))
        df_l3_va = build_l3_fast(_make_state_map(df_l2.iloc[va], va_l2_pred))

        X3_tr = df_l3_tr[l3_full_cols].to_numpy(dtype=np.float32)
        y3_tr = df_l3_tr["final_frame"].to_numpy(dtype=np.int64)
        g3_tr = df_l3_tr["session_id"].to_numpy()
        pw3 = max(1, int(len(y3_tr) - y3_tr.sum())) / max(1, int(y3_tr.sum()))
        l3_clf_base = make_experiment_models(pw3)["RandomForest"]
        th_l3 = _tune_th_inner_cv(l3_clf_base, X3_tr, y3_tr, g3_tr, beta=2.0)
        l3_clf = clone(l3_clf_base).fit(X3_tr, y3_tr)

        va_l3_probs = l3_clf.predict_proba(df_l3_va[l3_full_cols].to_numpy(dtype=np.float32))[:, 1]
        prob_map = {(sid, fn): float(p) for sid, fn, p in zip(df_l3_va["session_id"].tolist(), df_l3_va["frame_filename"].tolist(), va_l3_probs.tolist())}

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
    df_f = pd.DataFrame(fold_rows)
    new_comp = {
        "config": name,
        "mode": mode,
        **agg,
        "fold_F2_mean": float(df_f["F2"].mean()),
        "fold_F2_std": float(df_f["F2"].std(ddof=1)),
        "fold_Prec_mean": float(df_f["Precision"].mean()),
        "fold_Prec_std": float(df_f["Precision"].std(ddof=1)),
        "fold_Rec_mean": float(df_f["Recall"].mean()),
        "fold_Rec_std": float(df_f["Recall"].std(ddof=1)),
        "runtime_sec": round(time.time() - t0, 2),
    }

    comp_df = pd.read_csv(OUT_DIR / "phase5_e2e_comparison.csv")
    comp_df = comp_df[comp_df["config"] != name]
    comp_df = pd.concat([comp_df, pd.DataFrame([new_comp])], ignore_index=True)
    comp_df.to_csv(OUT_DIR / "phase5_e2e_comparison.csv", index=False)

    dom_rows = []
    for d_name, grp in df_l2.groupby("domain_type", sort=False):
        idx = grp.index.to_numpy()
        dm = _compute_e2e_metrics(gt_final[idx], e2e_prob[idx], e2e_pred[idx], y2[idx], l2_oof_pred[idx])
        dm["config"] = name
        dm["domain_type"] = d_name
        dom_rows.append(dm)
    dom_df = pd.read_csv(OUT_DIR / "phase5_e2e_per_domain.csv")
    dom_df = dom_df[dom_df["config"] != name]
    dom_df = pd.concat([dom_df, pd.DataFrame(dom_rows)], ignore_index=True)
    dom_df.to_csv(OUT_DIR / "phase5_e2e_per_domain.csv", index=False)

    fold_df = pd.read_csv(OUT_DIR / "phase5_e2e_fold_metrics.csv")
    fold_df = fold_df[fold_df["config"] != name]
    fold_df = pd.concat([fold_df, df_f], ignore_index=True)
    fold_df.to_csv(OUT_DIR / "phase5_e2e_fold_metrics.csv", index=False)

    if agg["F2"] >= float(comp_df["F2"].max()):
        oof_df = df_l2[["session_id", "domain_type", "frame_id", "frame_filename", "timestamp_sec", "chronological_idx", "state_frame", "gt_final"]].copy()
        oof_df["best_config"] = name
        oof_df["pred_l2_prob"] = l2_oof_prob
        oof_df["pred_l2_state"] = l2_oof_pred
        oof_df["pred_e2e_prob"] = e2e_prob
        oof_df["pred_e2e_final"] = e2e_pred
        oof_df.to_csv(OUT_DIR / "phase5_best_e2e_oof_4512.csv", index=False)

    print(
        f"[E2E {name}] L2_Prec={agg['l2_Precision']:.4f} L2_Rec={agg['l2_Recall']:.4f} lost_L3={agg['lost_l3_finals']} "
        f"cond_L3_Rec={agg['cond_l3_Recall']:.4f} | E2E Prec={agg['Precision']:.4f} Rec={agg['Recall']:.4f} "
        f"F1={agg['F1']:.4f} F2={agg['F2']:.4f} TP={agg['TP']} FP={agg['FP']} FN={agg['FN']} ({time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
