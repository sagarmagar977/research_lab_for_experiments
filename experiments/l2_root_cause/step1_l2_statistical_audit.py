"""
Phase 1 & 2 Step 1: E0 L2 OOF Native RF Tree-Path Contributions & Statistical Audit.

Strictly isolated under `experiments/l2_root_cause/`.
Reads `datasets/L2/combined.csv` and `experiments/fp_root_cause_c/oof_predictions_4512.csv`.
Asserts exact E0 L2 counts (TP=961, FP=1652, FN=145, TN=1754, propagated_to_l3_fp=567, lost_l3_finals=26)
and exact tree-path contribution agreement (< 1e-5).
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.base import clone
from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from experiments.fe_e1_e4.config import (
    N_INNER_TH_SPLITS,
    THRESHOLD_GRID,
    get_outer_splits,
    make_experiment_models,
)
from modules.features.l2_extractor import L2_ALL_FEATURES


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


def _compute_native_rf_contributions(rf_clf, X_imp: np.ndarray, n_features: int) -> Tuple[np.ndarray, np.ndarray]:
    n_samples = X_imp.shape[0]
    n_trees = len(rf_clf.estimators_)
    bias = np.zeros(n_samples, dtype=np.float64)
    contrib = np.zeros((n_samples, n_features), dtype=np.float64)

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

    bias /= n_trees
    contrib /= n_trees
    rf_probs = rf_clf.predict_proba(X_imp)[:, 1]
    max_err = float(np.max(np.abs((bias + contrib.sum(axis=1)) - rf_probs)))
    assert max_err < 1e-5, f"Tree-path contribution mismatch: max_err={max_err}"
    return bias, contrib


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
    if pooled < 1e-12:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled)


def _overlap_coef(a: np.ndarray, b: np.ndarray, bins: int = 20) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    lo, hi = float(min(np.min(a), np.min(b))), float(max(np.max(a), np.max(b)))
    if hi - lo < 1e-12:
        return 1.0
    ha, _ = np.histogram(a, bins=bins, range=(lo, hi))
    hb, _ = np.histogram(b, bins=bins, range=(lo, hi))
    return float(np.sum(np.minimum(ha / max(1, ha.sum()), hb / max(1, hb.sum()))))


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = q
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_l2 = pd.read_csv(ROOT / "datasets" / "L2" / "combined.csv")
    df_oof = pd.read_csv(ROOT / "experiments" / "fp_root_cause_c" / "oof_predictions_4512.csv")

    merged = df_l2.merge(
        df_oof[["session_id", "frame_filename", "orig_l2_row_idx", "img_path", "fold", "pred_l2_prob", "th_l2", "pred_l2_state", "gt_final", "pred_final"]],
        on=["session_id", "frame_filename"],
        how="inner",
    )
    assert len(merged) == 4512, f"Merge mismatch: {len(merged)}"
    assert (merged["state_frame"].values == df_l2["state_frame"].values).all()

    merged["l2_group"] = [
        "TP" if (gt == 1 and pr == 1) else ("FP" if (gt == 0 and pr == 1) else ("FN" if (gt == 1 and pr == 0) else "TN"))
        for gt, pr in zip(merged["state_frame"].tolist(), merged["pred_l2_state"].tolist())
    ]
    merged["propagated_to_l3_fp"] = ((merged["l2_group"] == "FP") & (merged["pred_final"] == 1)).astype(int)
    merged["is_lost_l3_final"] = ((merged["l2_group"] == "FN") & (merged["gt_final"] == 1)).astype(int)

    assert int((merged["l2_group"] == "TP").sum()) == 961
    assert int((merged["l2_group"] == "FP").sum()) == 1652
    assert int((merged["l2_group"] == "FN").sum()) == 145
    assert int((merged["l2_group"] == "TN").sum()) == 1754
    assert int(merged["propagated_to_l3_fp"].sum()) == 567
    assert int(merged["is_lost_l3_final"].sum()) == 26

    # Reconstruct 7 outer-fold E0 L2 RandomForest models to extract exact OOF tree-path contributions
    feats = list(L2_ALL_FEATURES)
    X = merged[feats].values.astype(np.float32)
    y = merged["state_frame"].values.astype(int)
    g = merged["session_id"].values
    pos_w = max(1, int(len(y) - y.sum())) / max(1, int(y.sum()))
    l2_base = make_experiment_models(pos_w)["RandomForest"]
    folds = get_outer_splits(merged, use_loso=False)

    all_bias = np.zeros(len(merged), dtype=np.float64)
    all_contrib = np.zeros((len(merged), len(feats)), dtype=np.float64)

    for f_idx, (tr, va) in enumerate(folds):
        th = _tune_th_inner_cv(l2_base, X[tr], y[tr], g[tr])
        clf = clone(l2_base).fit(X[tr], y[tr])
        X_va_imp = clf.named_steps["imp"].transform(X[va])
        p_va = clf.predict_proba(X[va])[:, 1]
        assert np.max(np.abs(p_va - merged.loc[va, "pred_l2_prob"].values)) < 1e-5, f"Fold {f_idx} prob mismatch"
        assert abs(th - float(merged.loc[va, "th_l2"].iloc[0])) < 1e-6, f"Fold {f_idx} th mismatch"

        b_va, c_va = _compute_native_rf_contributions(clf.named_steps["clf"], X_va_imp, len(feats))
        all_bias[va] = b_va
        all_contrib[va] = c_va

    np.savez_compressed(
        OUT_DIR / "l2_tree_contributions_4512x47.npz",
        orig_l2_row_idx=merged["orig_l2_row_idx"].values,
        bias=all_bias,
        contributions=all_contrib,
        features=np.array(feats),
    )

    # 1. l2_feature_comparison.csv
    comp_rows = []
    subgroups = [
        ("TP", merged["l2_group"] == "TP"),
        ("FP", merged["l2_group"] == "FP"),
        ("FN", merged["l2_group"] == "FN"),
        ("TN", merged["l2_group"] == "TN"),
        ("FP_Propagated_to_L3", merged["propagated_to_l3_fp"] == 1),
        ("FN_Lost_L3_Final", merged["is_lost_l3_final"] == 1),
    ]
    for col in feats:
        for gname, mask in subgroups:
            vals = merged.loc[mask, col]
            arr = vals.dropna().values.astype(np.float64)
            q25, q75 = np.percentile(arr, [25, 75]) if len(arr) else (np.nan, np.nan)
            comp_rows.append({
                "feature": col,
                "group": gname,
                "n": len(arr),
                "missing_freq": round(float(vals.isna().mean()), 5),
                "mean": round(float(np.mean(arr)), 5),
                "std": round(float(np.std(arr, ddof=1)), 5) if len(arr) > 1 else 0.0,
                "median": round(float(np.median(arr)), 5),
                "iqr": round(float(q75 - q25), 5),
                "min": round(float(np.min(arr)), 5),
                "max": round(float(np.max(arr)), 5),
            })
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "l2_feature_comparison.csv", index=False)

    # Within-session centered values
    df_cent = merged[["session_id", "domain_type", "l2_group", "propagated_to_l3_fp"] + feats].copy()
    for col in feats:
        df_cent[col] = df_cent[col] - df_cent.groupby("session_id")[col].transform("mean")

    fp_m = (merged["l2_group"] == "FP").values
    tp_m = (merged["l2_group"] == "TP").values
    fn_m = (merged["l2_group"] == "FN").values
    tn_m = (merged["l2_group"] == "TN").values

    # 2. l2_feature_effect_sizes.csv
    eff_rows = []
    comp_pairs = [
        ("FP_vs_TP", fp_m, tp_m),
        ("FP_vs_TN", fp_m, tn_m),
        ("FN_vs_TP", fn_m, tp_m),
        ("FP_Propagated_to_L3_vs_TP", (merged["propagated_to_l3_fp"] == 1).values, tp_m),
    ]
    for cname, m1, m2 in comp_pairs:
        pvals, tmp = [], []
        for j, col in enumerate(feats):
            a = merged.loc[m1, col].dropna().values.astype(np.float64)
            b = merged.loc[m2, col].dropna().values.astype(np.float64)
            ac = df_cent.loc[m1, col].dropna().values.astype(np.float64)
            bc = df_cent.loc[m2, col].dropna().values.astype(np.float64)
            d_raw = _cohens_d(a, b)
            d_within = _cohens_d(ac, bc)
            ov = _overlap_coef(a, b)
            u_stat, pval = mannwhitneyu(a, b, alternative="two-sided")
            pvals.append(float(pval))

            dom_ds = {}
            for dom in ["Slides", "Math", "Coding"]:
                dm = (merged["domain_type"] == dom).values
                ad = merged.loc[m1 & dm, col].dropna().values.astype(np.float64)
                bd = merged.loc[m2 & dm, col].dropna().values.astype(np.float64)
                dom_ds[dom.lower()] = round(_cohens_d(ad, bd), 4)

            tmp.append({
                "comparison": cname,
                "feature": col,
                "cohens_d": round(d_raw, 4),
                "abs_cohens_d": round(abs(d_raw), 4),
                "within_session_d": round(d_within, 4),
                "mw_auc": round(float(u_stat / max(1, len(a) * len(b))), 4),
                "overlap_coef": round(ov, 4),
                "p_value": float(pval),
                "slides_d": dom_ds["slides"],
                "math_d": dom_ds["math"],
                "coding_d": dom_ds["coding"],
                "fp_contrib_mean": round(float(np.mean(all_contrib[fp_m, j])), 5),
                "tp_contrib_mean": round(float(np.mean(all_contrib[tp_m, j])), 5),
                "fn_contrib_mean": round(float(np.mean(all_contrib[fn_m, j])), 5),
                "tn_contrib_mean": round(float(np.mean(all_contrib[tn_m, j])), 5),
                "fp_pos_push_mean": round(float(np.mean(np.maximum(0.0, all_contrib[fp_m, j]))), 5),
                "fp_pos_push_frac": round(float(np.mean(all_contrib[fp_m, j] > 0)), 4),
            })
        qvals = _bh_fdr(np.array(pvals))
        for r, qv in zip(tmp, qvals):
            r["fdr_q"] = float(qv)
        eff_rows.extend(tmp)

    pd.DataFrame(eff_rows).sort_values(["comparison", "abs_cohens_d"], ascending=[True, False]).to_csv(
        OUT_DIR / "l2_feature_effect_sizes.csv", index=False
    )

    # 3. l2_domain_error_analysis.csv & l2_session_error_analysis.csv
    def _slice_summary(sub: pd.DataFrame, sub_contrib: np.ndarray) -> Dict:
        yt = sub["state_frame"].values
        yd = sub["pred_l2_state"].values
        tp = int(((yt == 1) & (yd == 1)).sum())
        fp = int(((yt == 0) & (yd == 1)).sum())
        fn = int(((yt == 1) & (yd == 0)).sum())
        tn = int(((yt == 0) & (yd == 0)).sum())
        spec = float(tn / max(1, tn + fp))
        lost_f = int(sub["is_lost_l3_final"].sum())
        ret_f = int(((sub["gt_final"] == 1) & (sub["pred_l2_state"] == 1)).sum())
        prop_fp = int(sub["propagated_to_l3_fp"].sum())

        fp_sub = sub[sub["l2_group"] == "FP"]
        ts_max = max(1.0, float(sub["timestamp_sec"].max()))
        ts_rel = fp_sub["timestamp_sec"].values / ts_max if len(fp_sub) else np.array([])
        q_cnt = [int(((ts_rel >= i * 0.25) & (ts_rel < (i + 1) * 0.25 + (0.01 if i == 3 else 0.0))).sum()) for i in range(4)]

        fp_mask_sub = (sub["l2_group"] == "FP").values
        if fp_mask_sub.sum() > 0:
            mc = np.mean(sub_contrib[fp_mask_sub], axis=0)
            tj = int(np.argmax(mc))
            top_f = f"{feats[tj]} ({mc[tj]:+.4f})"
        else:
            top_f = "none"

        return {
            "total_l1": len(sub), "gt_l2_states": int(yt.sum()), "pred_l2_states": int(yd.sum()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(float(precision_score(yt, yd, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yd, zero_division=0)), 4),
            "specificity": round(spec, 4),
            "f1": round(float(f1_score(yt, yd, zero_division=0)), 4),
            "f2": round(float(fbeta_score(yt, yd, beta=2.0, zero_division=0)), 4),
            "retained_l3_finals": ret_f, "lost_l3_finals": lost_f,
            "fp_propagated_to_l3": prop_fp,
            "fp_l3_propagation_pct": round(100.0 * prop_fp / max(1, fp), 1),
            "fp_q1": q_cnt[0], "fp_q2": q_cnt[1], "fp_q3": q_cnt[2], "fp_q4": q_cnt[3],
            "top_fp_push_feature": top_f,
        }

    dom_rows = []
    for dom in ["Slides", "Math", "Coding"]:
        dm = (merged["domain_type"] == dom).values
        rec = _slice_summary(merged[dm], all_contrib[dm])
        rec["domain_type"] = dom
        dom_rows.append(rec)
    pd.DataFrame(dom_rows).to_csv(OUT_DIR / "l2_domain_error_analysis.csv", index=False)

    sess_rows = []
    for sid, s_sub in merged.groupby("session_id"):
        sm = (merged["session_id"] == sid).values
        rec = _slice_summary(s_sub, all_contrib[sm])
        rec["session_id"] = sid
        rec["domain_type"] = str(s_sub["domain_type"].iloc[0])
        rec["fold"] = int(s_sub["fold"].iloc[0])
        sess_rows.append(rec)
    pd.DataFrame(sess_rows).sort_values("fp", ascending=False).to_csv(OUT_DIR / "l2_session_error_analysis.csv", index=False)

    # 4. l2_probability_analysis.csv
    prob_rows = []
    for f_idx, grp in merged.groupby("fold"):
        th = float(grp["th_l2"].iloc[0])
        b_mean = float(np.mean(all_bias[(merged["fold"] == f_idx).values]))
        margin = grp["pred_l2_prob"].values - th
        for bname, lo, hi in [
            ("margin_[-0.10,0.00)", -0.10, 0.0),
            ("margin_[0.00,0.05)", 0.0, 0.05),
            ("margin_[0.05,0.10)", 0.05, 0.10),
            ("margin_[0.10,0.20)", 0.10, 0.20),
            ("margin_[0.20,1.00]", 0.20, 1.01),
        ]:
            sub = grp[(margin >= lo) & (margin < hi)]
            prob_rows.append({
                "section": "fold_margin_band", "fold": int(f_idx), "th_l2": round(th, 4),
                "mean_tree_bias": round(b_mean, 5), "band": bname, "n": len(sub),
                "tp": int((sub["l2_group"] == "TP").sum()),
                "fp": int((sub["l2_group"] == "FP").sum()),
                "fp_propagated_to_l3": int(sub["propagated_to_l3_fp"].sum()),
                "fn": int((sub["l2_group"] == "FN").sum()),
                "fn_lost_l3_final": int(sub["is_lost_l3_final"].sum()),
                "tn": int((sub["l2_group"] == "TN").sum()),
            })

    yp = merged["pred_l2_prob"].values
    th_vec = merged["th_l2"].values
    gf = merged["gt_final"].values
    for shift in [0.0, 0.025, 0.05, 0.075, 0.10, 0.15]:
        yd_s = (yp >= (th_vec + shift)).astype(int)
        tp_s = int(((y == 1) & (yd_s == 1)).sum())
        fp_s = int(((y == 0) & (yd_s == 1)).sum())
        fn_s = int(((y == 1) & (yd_s == 0)).sum())
        tn_s = int(((y == 0) & (yd_s == 0)).sum())
        lost_s = int(((gf == 1) & (yd_s == 0)).sum())
        prob_rows.append({
            "section": "l2_counterfactual_shift", "fold": -1,
            "th_l2": round(float(np.mean(th_vec) + shift), 4),
            "mean_tree_bias": round(float(np.mean(all_bias)), 5),
            "band": f"shift_+{shift:.3f}", "n": int(yd_s.sum()),
            "tp": tp_s, "fp": fp_s, "fp_propagated_to_l3": -1,
            "fn": fn_s, "fn_lost_l3_final": lost_s, "tn": tn_s,
            "precision": round(float(precision_score(y, yd_s, zero_division=0)), 4),
            "recall": round(float(recall_score(y, yd_s, zero_division=0)), 4),
            "specificity": round(float(tn_s / max(1, tn_s + fp_s)), 4),
            "f1": round(float(f1_score(y, yd_s, zero_division=0)), 4),
            "f2": round(float(fbeta_score(y, yd_s, beta=2.0, zero_division=0)), 4),
        })
    pd.DataFrame(prob_rows).to_csv(OUT_DIR / "l2_probability_analysis.csv", index=False)

    # Save enriched 4512 L2 table for Step 2
    merged.to_csv(OUT_DIR / "l2_oof_enriched_4512.csv", index=False)
    print("Step 1 L2 audit complete: TP=961, FP=1652 (567->L3_FP), FN=145 (26 lost_L3_finals), TN=1754")


if __name__ == "__main__":
    main()

