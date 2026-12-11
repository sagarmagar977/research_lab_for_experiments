"""
Step 2: Statistical Feature Audit, Native RF Contribution Analysis,
Domain/Session Breakdown, and Probability/Threshold Diagnostics.

Reads only from `experiments/fp_root_cause_c/` snapshots produced in Step 1.
Writes all CSVs strictly inside `experiments/fp_root_cause_c/`.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score

OUT_DIR = Path(__file__).resolve().parent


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
    """Histogram intersection overlap coefficient in [0, 1] between two distributions."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    lo = float(min(np.min(a), np.min(b)))
    hi = float(max(np.max(a), np.max(b)))
    if hi - lo < 1e-12:
        return 1.0
    ha, _ = np.histogram(a, bins=bins, range=(lo, hi), density=False)
    hb, _ = np.histogram(b, bins=bins, range=(lo, hi), density=False)
    pa = ha / max(1, ha.sum())
    pb = hb / max(1, hb.sum())
    return float(np.sum(np.minimum(pa, pb)))


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values."""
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
    df_oof = pd.read_csv(OUT_DIR / "oof_predictions_4512.csv")
    df_l3 = pd.read_csv(OUT_DIR / "l3_feature_matrix_2613x51.csv")
    npz = np.load(OUT_DIR / "l3_tree_contributions_2613x51.npz", allow_pickle=False)

    features: List[str] = npz["features"].tolist()
    bias = npz["bias"]
    contrib = npz["contributions"]
    pair_counts = npz["pair_counts"]
    assert len(df_l3) == len(contrib) == 2613

    # Attach within-session centered features for confounding-free effect size
    df_centered = df_l3[["session_id", "domain_type", "l3_group"] + features].copy()
    for col in features:
        df_centered[col] = df_centered[col] - df_centered.groupby("session_id")[col].transform("mean")

    groups_l3 = ["TP", "FP", "FN_in_L3", "TN_in_L3"]

    # 1. feature_group_comparison.csv
    comp_rows = []
    for col in features:
        for grp in groups_l3:
            vals = df_l3.loc[df_l3["l3_group"] == grp, col]
            arr = vals.dropna().values.astype(np.float64)
            q25, q75 = np.percentile(arr, [25, 75]) if len(arr) else (np.nan, np.nan)
            comp_rows.append({
                "feature": col,
                "group": grp,
                "n": len(arr),
                "missing_freq": round(float(vals.isna().mean()), 5),
                "mean": round(float(np.mean(arr)), 5),
                "std": round(float(np.std(arr, ddof=1)), 5) if len(arr) > 1 else 0.0,
                "median": round(float(np.median(arr)), 5),
                "iqr": round(float(q75 - q25), 5),
                "min": round(float(np.min(arr)), 5),
                "max": round(float(np.max(arr)), 5),
            })
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "feature_group_comparison.csv", index=False)

    # 2. feature_effect_sizes.csv
    eff_rows = []
    pairs = [("FP", "TP"), ("FP", "TN_in_L3"), ("FN_in_L3", "TP")]
    for g1, g2 in pairs:
        pvals = []
        tmp_rows = []
        for col in features:
            a = df_l3.loc[df_l3["l3_group"] == g1, col].dropna().values.astype(np.float64)
            b = df_l3.loc[df_l3["l3_group"] == g2, col].dropna().values.astype(np.float64)
            ac = df_centered.loc[df_centered["l3_group"] == g1, col].dropna().values.astype(np.float64)
            bc = df_centered.loc[df_centered["l3_group"] == g2, col].dropna().values.astype(np.float64)

            d_raw = _cohens_d(a, b)
            d_within = _cohens_d(ac, bc)
            ov = _overlap_coef(a, b)
            u_stat, pval = mannwhitneyu(a, b, alternative="two-sided")
            auc_mw = float(u_stat / max(1, len(a) * len(b)))
            pvals.append(float(pval))

            dom_ds = {}
            for dom in ["Slides", "Math", "Coding"]:
                ad = df_l3.loc[(df_l3["l3_group"] == g1) & (df_l3["domain_type"] == dom), col].dropna().values
                bd = df_l3.loc[(df_l3["l3_group"] == g2) & (df_l3["domain_type"] == dom), col].dropna().values
                dom_ds[dom.lower()] = round(_cohens_d(ad, bd), 4)

            tmp_rows.append({
                "comparison": f"{g1}_vs_{g2}",
                "feature": col,
                "cohens_d": round(d_raw, 4),
                "abs_cohens_d": round(abs(d_raw), 4),
                "within_session_d": round(d_within, 4),
                "mw_auc": round(auc_mw, 4),
                "overlap_coef": round(ov, 4),
                "p_value": float(pval),
                "slides_d": dom_ds["slides"],
                "math_d": dom_ds["math"],
                "coding_d": dom_ds["coding"],
            })
        qvals = _bh_fdr(np.array(pvals))
        for r, qv in zip(tmp_rows, qvals):
            r["fdr_q"] = float(qv)
        eff_rows.extend(tmp_rows)

    df_eff = pd.DataFrame(eff_rows).sort_values(["comparison", "abs_cohens_d"], ascending=[True, False])
    df_eff.to_csv(OUT_DIR / "feature_effect_sizes.csv", index=False)

    # 3. feature_importance_fp_tp.csv (native exact tree-path contributions + interactions)
    fp_mask = (df_l3["l3_group"] == "FP").values
    tp_mask = (df_l3["l3_group"] == "TP").values
    fn_mask = (df_l3["l3_group"] == "FN_in_L3").values
    tn_mask = (df_l3["l3_group"] == "TN_in_L3").values

    fp_pos_mat = (contrib[fp_mask] > 0).astype(np.float64)
    co_pos_fp = (fp_pos_mat.T @ fp_pos_mat) / max(1, int(fp_mask.sum()))

    imp_rows = []
    for j, col in enumerate(features):
        c_fp = contrib[fp_mask, j]
        c_tp = contrib[tp_mask, j]
        c_fn = contrib[fn_mask, j]
        c_tn = contrib[tn_mask, j]

        # Top co-positive partner on FPs (excluding self)
        co_row = co_pos_fp[j].copy()
        co_row[j] = -1.0
        best_partner_idx = int(np.argmax(co_row))

        # Top forest parent/child split partner
        pc_row = (pair_counts[j] + pair_counts[:, j]).copy()
        pc_row[j] = -1
        best_split_idx = int(np.argmax(pc_row))

        imp_rows.append({
            "feature": col,
            "fp_contrib_mean": round(float(np.mean(c_fp)), 5),
            "fp_contrib_median": round(float(np.median(c_fp)), 5),
            "fp_pos_push_mean": round(float(np.mean(np.maximum(0.0, c_fp))), 5),
            "fp_pos_push_frac": round(float(np.mean(c_fp > 0)), 4),
            "tp_contrib_mean": round(float(np.mean(c_tp)), 5),
            "fn_contrib_mean": round(float(np.mean(c_fn)), 5),
            "tn_contrib_mean": round(float(np.mean(c_tn)), 5),
            "gap_fp_minus_tn": round(float(np.mean(c_fp) - np.mean(c_tn)), 5),
            "gap_tp_minus_fp": round(float(np.mean(c_tp) - np.mean(c_fp)), 5),
            "top_fp_copos_partner": features[best_partner_idx],
            "top_fp_copos_rate": round(float(co_row[best_partner_idx]), 4),
            "top_tree_split_partner": features[best_split_idx],
            "top_tree_split_count": int(pc_row[best_split_idx]),
        })
    df_imp = pd.DataFrame(imp_rows).sort_values("fp_pos_push_mean", ascending=False)
    df_imp.to_csv(OUT_DIR / "feature_importance_fp_tp.csv", index=False)

    # 4. probability_threshold_analysis.csv
    th_rows = []
    # Per-fold threshold & margin bands
    for f_idx, grp in df_l3.groupby("fold"):
        th = float(grp["th_l3"].iloc[0])
        b_mean = float(np.mean(bias[(df_l3["fold"] == f_idx).values]))
        margin = grp["pred_l3_prob"].values - th
        for band_name, lo, hi in [
            ("margin_[0.00,0.05)", 0.0, 0.05),
            ("margin_[0.05,0.10)", 0.05, 0.10),
            ("margin_[0.10,0.20)", 0.10, 0.20),
            ("margin_[0.20,1.00]", 0.20, 1.01),
            ("margin_[-0.10,0.00)", -0.10, 0.0),
        ]:
            m_mask = (margin >= lo) & (margin < hi)
            sub = grp[m_mask]
            th_rows.append({
                "section": "fold_margin_band",
                "fold": int(f_idx),
                "th_l3": round(th, 4),
                "mean_tree_bias": round(b_mean, 5),
                "band": band_name,
                "n": int(len(sub)),
                "tp": int((sub["l3_group"] == "TP").sum()),
                "fp": int((sub["l3_group"] == "FP").sum()),
                "fn": int((sub["l3_group"] == "FN_in_L3").sum()),
                "tn": int((sub["l3_group"] == "TN_in_L3").sum()),
            })

    # Counterfactual threshold shift across full 4,512 E2E rows
    yt_all = df_oof["gt_final"].values
    yp_all = df_oof["pred_l3_prob"].values
    l2_all = df_oof["pred_l2_state"].values
    th_vec = df_oof["th_l3"].values
    for shift in [0.0, 0.05, 0.10, 0.15, 0.20]:
        yd_s = ((l2_all == 1) & (yp_all >= (th_vec + shift))).astype(int)
        th_rows.append({
            "section": "e2e_counterfactual_shift",
            "fold": -1,
            "th_l3": round(float(np.mean(th_vec) + shift), 4),
            "mean_tree_bias": round(float(np.mean(bias)), 5),
            "band": f"shift_+{shift:.2f}",
            "n": int(yd_s.sum()),
            "tp": int(((yt_all == 1) & (yd_s == 1)).sum()),
            "fp": int(((yt_all == 0) & (yd_s == 1)).sum()),
            "fn": int(((yt_all == 1) & (yd_s == 0)).sum()),
            "tn": int(((yt_all == 0) & (yd_s == 0)).sum()),
            "precision": round(float(precision_score(yt_all, yd_s, zero_division=0)), 4),
            "recall": round(float(recall_score(yt_all, yd_s, zero_division=0)), 4),
            "f1": round(float(f1_score(yt_all, yd_s, zero_division=0)), 4),
            "f2": round(float(fbeta_score(yt_all, yd_s, beta=2.0, zero_division=0)), 4),
        })
    pd.DataFrame(th_rows).to_csv(OUT_DIR / "probability_threshold_analysis.csv", index=False)

    # 5. domain_error_analysis.csv & session_error_analysis.csv
    def _summarize_slice(sub_oof: pd.DataFrame, sub_l3: pd.DataFrame, sub_contrib: np.ndarray) -> Dict:
        yt = sub_oof["gt_final"].values
        yd = sub_oof["pred_final"].values
        tp = int(((yt == 1) & (yd == 1)).sum())
        fp = int(((yt == 0) & (yd == 1)).sum())
        fn = int(((yt == 1) & (yd == 0)).sum())
        tn = int(((yt == 0) & (yd == 0)).sum())

        fp_rows = sub_oof[sub_oof["e2e_group"] == "FP"]
        fp_from_l2_bg = int((fp_rows["gt_l2_state"] == 0).sum())
        fp_from_gt_state = int((fp_rows["gt_l2_state"] == 1).sum())

        # Timestamp quartile distribution of FPs
        ts_max = max(1.0, float(sub_oof["timestamp_sec"].max()))
        ts_rel = fp_rows["timestamp_sec"].values / ts_max if len(fp_rows) else np.array([])
        q_counts = [
            int(((ts_rel >= i * 0.25) & (ts_rel < (i + 1) * 0.25 + (0.01 if i == 3 else 0.0))).sum())
            for i in range(4)
        ]

        # Top pushing feature on FPs in this slice
        fp_l3_mask = (sub_l3["l3_group"] == "FP").values
        if fp_l3_mask.sum() > 0:
            mean_c = np.mean(sub_contrib[fp_l3_mask], axis=0)
            top_j = int(np.argmax(mean_c))
            top_feat = f"{features[top_j]} ({mean_c[top_j]:+.4f})"
        else:
            top_feat = "none"

        return {
            "total_l1": len(sub_oof),
            "l2_pred_states": int(sub_oof["pred_l2_state"].sum()),
            "gt_finals": int(yt.sum()),
            "pred_finals": int(yd.sum()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(float(precision_score(yt, yd, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yd, zero_division=0)), 4),
            "f1": round(float(f1_score(yt, yd, zero_division=0)), 4),
            "f2": round(float(fbeta_score(yt, yd, beta=2.0, zero_division=0)), 4),
            "fp_from_upstream_l2_bg": fp_from_l2_bg,
            "fp_from_gt_interm_state": fp_from_gt_state,
            "fp_upstream_bg_pct": round(100.0 * fp_from_l2_bg / max(1, fp), 1),
            "fp_q1": q_counts[0], "fp_q2": q_counts[1], "fp_q3": q_counts[2], "fp_q4": q_counts[3],
            "top_fp_push_feature": top_feat,
        }

    dom_rows = []
    for dom in ["Slides", "Math", "Coding"]:
        s_oof = df_oof[df_oof["domain_type"] == dom]
        m_l3 = (df_l3["domain_type"] == dom).values
        rec = _summarize_slice(s_oof, df_l3[m_l3], contrib[m_l3])
        rec["domain_type"] = dom
        dom_rows.append(rec)
    pd.DataFrame(dom_rows).to_csv(OUT_DIR / "domain_error_analysis.csv", index=False)

    sess_rows = []
    for sid, s_oof in df_oof.groupby("session_id"):
        m_l3 = (df_l3["session_id"] == sid).values
        rec = _summarize_slice(s_oof, df_l3[m_l3], contrib[m_l3])
        rec["session_id"] = sid
        rec["domain_type"] = str(s_oof["domain_type"].iloc[0])
        rec["fold"] = int(s_oof["fold"].iloc[0])
        sess_rows.append(rec)
    pd.DataFrame(sess_rows).sort_values("fp", ascending=False).to_csv(OUT_DIR / "session_error_analysis.csv", index=False)

    print("Step 2 statistical, explanation, domain, session, and threshold CSVs generated successfully.")


if __name__ == "__main__":
    main()

