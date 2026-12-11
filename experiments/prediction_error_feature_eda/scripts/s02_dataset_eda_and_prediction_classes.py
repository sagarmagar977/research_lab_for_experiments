"""
Step 2: Investigation A (Complete Dataset, Domain, & Session EDA) and
Investigation B (Feature Distributions & Effect Sizes Across TP, FP, FN, TN).

Covers all three scopes independently:
  1. L2 E0 Baseline (4,512 x 47)
  2. L3 Oracle E0 Baseline (1,106 x 35)
  3. L3 Config C E2E (2,613 x 51)
"""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, kurtosis, mannwhitneyu, skew

EDA_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = EDA_DIR / "tables"
PLOTS_DIR = EDA_DIR / "plots"


def _classify_dist_shape(arr: np.ndarray) -> str:
    if len(arr) < 5:
        return "sparse"
    uniq = np.unique(arr)
    if len(uniq) <= 2 and set(uniq).issubset({0.0, 1.0}):
        return "binary"
    zero_frac = float(np.mean(arr == 0.0))
    sk = float(skew(arr, bias=False)) if np.std(arr) > 1e-12 else 0.0
    ku = float(kurtosis(arr, bias=False)) if np.std(arr) > 1e-12 else 0.0
    if zero_frac >= 0.40 and sk > 1.0:
        return "zero_inflated_right_skewed"
    if sk > 1.0:
        return "right_skewed_heavy_tail" if ku > 3.0 else "right_skewed"
    if sk < -1.0:
        return "left_skewed_heavy_tail" if ku > 3.0 else "left_skewed"
    if ku > 3.0:
        return "symmetric_heavy_tail"
    return "approx_symmetric"


def _cohens_d_ci(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0, 0.0, 0.0
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
    if pooled < 1e-12:
        return 0.0, 0.0, 0.0
    d = float((np.mean(a) - np.mean(b)) / pooled)
    se = np.sqrt((na + nb) / (na * nb) + (d * d) / (2.0 * (na + nb)))
    return d, float(d - 1.96 * se), float(d + 1.96 * se)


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
    if m == 0:
        return pvals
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


def _eta_squared(values: np.ndarray, groups: np.ndarray) -> float:
    mask = ~np.isnan(values)
    v = values[mask]
    g = groups[mask]
    if len(v) < 3:
        return 0.0
    mu = float(np.mean(v))
    sst = float(np.sum((v - mu) ** 2))
    if sst < 1e-12:
        return 0.0
    ssb = 0.0
    for grp_val in np.unique(g):
        sub = v[g == grp_val]
        if len(sub) > 0:
            ssb += len(sub) * (float(np.mean(sub)) - mu) ** 2
    return float(np.clip(ssb / sst, 0.0, 1.0))


def _within_domain_session_eta2(df: pd.DataFrame, col: str) -> float:
    """Compute session eta^2 after subtracting domain means (pure recording/session identity)."""
    vals = df[col].values.astype(np.float64)
    dom_mu = df.groupby("domain_type")[col].transform("mean").values.astype(np.float64)
    resid = vals - dom_mu
    return _eta_squared(resid, df["session_id"].values)


def _run_investigation_a(df: pd.DataFrame, feat_cols: List[str], target_col: str, scope_name: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run complete Dataset, Domain, and Session EDA for a scope."""
    val_df = pd.DataFrame({c: df[f"val_{c}"].values for c in feat_cols})
    val_df["session_id"] = df["session_id"].values
    val_df["domain_type"] = df["domain_type"].values
    val_df[target_col] = df[target_col].values

    # Check exact/near-duplicate feature pairs
    corr_abs = val_df[feat_cols].corr().abs()
    dup_map: Dict[str, str] = {}
    for i, c1 in enumerate(feat_cols):
        partners = []
        for j, c2 in enumerate(feat_cols):
            if i != j and pd.notna(corr_abs.iloc[i, j]) and corr_abs.iloc[i, j] >= 0.9999:
                partners.append(c2)
        dup_map[c1] = ";".join(partners) if partners else ""

    eda_rows = []
    miss_out_rows = []
    dom_rows = []
    sess_rows = []

    p_dom_list = []
    for col in feat_cols:
        s = val_df[col]
        arr_raw = s.values.astype(np.float64)
        n_miss = int(np.isnan(arr_raw).sum())
        n_inf = int(np.isinf(arr_raw).sum())
        arr = arr_raw[np.isfinite(arr_raw)]
        n_valid = len(arr)

        if n_valid > 0:
            q05, q25, q50, q75, q95 = np.percentile(arr, [5, 25, 50, 75, 95])
            iqr = float(q75 - q25)
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1)) if n_valid > 1 else 0.0
            iqr_out_pct = float(np.mean((arr < q25 - 1.5 * iqr) | (arr > q75 + 1.5 * iqr)) * 100.0) if iqr > 1e-12 else 0.0
            z_out_pct = float(np.mean(np.abs((arr - mu) / sd) > 3.0) * 100.0) if sd > 1e-12 else 0.0
            zero_pct = float(np.mean(arr == 0.0) * 100.0)
            _, counts = np.unique(arr, return_counts=True)
            mode_pct = float(np.max(counts) / n_valid * 100.0)
            is_const = bool(sd < 1e-12)
            is_near_const = bool((not is_const) and (mode_pct >= 95.0))
            sk = float(skew(arr, bias=False)) if sd > 1e-12 else 0.0
            ku = float(kurtosis(arr, bias=False)) if sd > 1e-12 else 0.0
            dshape = _classify_dist_shape(arr)
        else:
            q05 = q25 = q50 = q75 = q95 = iqr = mu = sd = iqr_out_pct = z_out_pct = zero_pct = mode_pct = sk = ku = np.nan
            is_const, is_near_const, dshape = True, True, "empty"

        eta_dom = _eta_squared(arr_raw, val_df["domain_type"].values)
        eta_sess = _eta_squared(arr_raw, val_df["session_id"].values)
        eta_sess_wd = _within_domain_session_eta2(val_df, col)

        dom_groups = [val_df.loc[val_df["domain_type"] == d, col].dropna().values for d in ["Slides", "Math", "Coding"]]
        try:
            h_dom, p_dom = kruskal(*[g for g in dom_groups if len(g) > 0])
        except ValueError:
            h_dom, p_dom = 0.0, 1.0
        p_dom_list.append(float(p_dom))

        eda_rows.append({
            "scope": scope_name,
            "feature": col,
            "n_total": len(val_df),
            "n_valid": n_valid,
            "missing_count": n_miss,
            "missing_pct": round(100.0 * n_miss / len(val_df), 4),
            "inf_count": n_inf,
            "zero_pct": round(zero_pct, 2),
            "mode_pct": round(mode_pct, 2),
            "is_constant": is_const,
            "is_near_constant": is_near_const,
            "exact_dup_partners": dup_map[col],
            "iqr_outlier_pct": round(iqr_out_pct, 2),
            "z3_outlier_pct": round(z_out_pct, 2),
            "min": round(float(np.min(arr)), 5) if n_valid else np.nan,
            "p05": round(float(q05), 5) if n_valid else np.nan,
            "p25": round(float(q25), 5) if n_valid else np.nan,
            "median": round(float(q50), 5) if n_valid else np.nan,
            "mean": round(mu, 5) if n_valid else np.nan,
            "std": round(sd, 5) if n_valid else np.nan,
            "p75": round(float(q75), 5) if n_valid else np.nan,
            "p95": round(float(q95), 5) if n_valid else np.nan,
            "max": round(float(np.max(arr)), 5) if n_valid else np.nan,
            "iqr": round(iqr, 5) if n_valid else np.nan,
            "skewness": round(sk, 3) if n_valid else np.nan,
            "kurtosis": round(ku, 3) if n_valid else np.nan,
            "dist_shape": dshape,
            "eta2_domain": round(eta_dom, 4),
            "eta2_session": round(eta_sess, 4),
            "eta2_session_within_domain": round(eta_sess_wd, 4),
            "kruskal_domain_H": round(float(h_dom), 2),
            "kruskal_domain_p": float(p_dom),
        })

        if n_miss > 0 or n_inf > 0 or iqr_out_pct >= 5.0 or is_const or is_near_const or dup_map[col]:
            miss_out_rows.append({
                "scope": scope_name,
                "feature": col,
                "missing_count": n_miss,
                "missing_pct": round(100.0 * n_miss / len(val_df), 4),
                "inf_count": n_inf,
                "iqr_outlier_pct": round(iqr_out_pct, 2),
                "z3_outlier_pct": round(z_out_pct, 2),
                "is_constant": is_const,
                "is_near_constant": is_near_const,
                "exact_dup_partners": dup_map[col],
            })

        # Domain distribution rows
        for dom in ["Slides", "Math", "Coding"]:
            sub = val_df.loc[val_df["domain_type"] == dom, col].dropna().values.astype(np.float64)
            q25d, q50d, q75d = np.percentile(sub, [25, 50, 75]) if len(sub) else (np.nan, np.nan, np.nan)
            dom_rows.append({
                "scope": scope_name,
                "domain_type": dom,
                "n_samples": int((val_df["domain_type"] == dom).sum()),
                "pos_rate": round(float(val_df.loc[val_df["domain_type"] == dom, target_col].mean()), 4),
                "feature": col,
                "mean": round(float(np.mean(sub)), 5) if len(sub) else np.nan,
                "std": round(float(np.std(sub, ddof=1)), 5) if len(sub) > 1 else 0.0,
                "median": round(float(q50d), 5) if len(sub) else np.nan,
                "iqr": round(float(q75d - q25d), 5) if len(sub) else np.nan,
            })

    q_dom = _bh_fdr(np.array(p_dom_list))
    for r, qv in zip(eda_rows, q_dom):
        r["kruskal_domain_fdr_q"] = float(qv)

    # Session-level distribution summary
    for sid, grp in val_df.groupby("session_id"):
        row = {
            "scope": scope_name,
            "session_id": sid,
            "domain_type": str(grp["domain_type"].iloc[0]),
            "n_samples": len(grp),
            "n_pos": int(grp[target_col].sum()),
            "n_neg": int(len(grp) - grp[target_col].sum()),
            "pos_rate": round(float(grp[target_col].mean()), 4),
        }
        for col in feat_cols:
            row[f"mean_{col}"] = round(float(grp[col].mean()), 4)
        sess_rows.append(row)

    return pd.DataFrame(eda_rows), pd.DataFrame(dom_rows), pd.DataFrame(sess_rows), pd.DataFrame(miss_out_rows)


def _run_investigation_b(df: pd.DataFrame, feat_cols: List[str], scope_name: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze feature distributions across TP, FP, FN, TN and all 5 required pairwise contrasts."""
    val_df = pd.DataFrame({c: df[f"val_{c}"].values for c in feat_cols})
    val_df["session_id"] = df["session_id"].values
    val_df["domain_type"] = df["domain_type"].values
    val_df["outcome"] = df["outcome"].values

    # Within-session centered values
    cent_df = val_df[["session_id", "outcome"] + feat_cols].copy()
    for col in feat_cols:
        cent_df[col] = cent_df[col] - cent_df.groupby("session_id")[col].transform("mean")

    stat_rows = []
    groups = ["TP", "FP", "FN", "TN"]
    for col in feat_cols:
        for grp in groups:
            s = val_df.loc[val_df["outcome"] == grp, col]
            arr = s.dropna().values.astype(np.float64)
            n_tot = len(s)
            miss_pct = round(100.0 * s.isna().mean(), 4) if n_tot > 0 else 0.0
            if len(arr) > 0:
                q25, q50, q75 = np.percentile(arr, [25, 50, 75])
                sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                stat_rows.append({
                    "scope": scope_name, "feature": col, "outcome": grp, "n": len(arr),
                    "missing_pct": miss_pct,
                    "mean": round(float(np.mean(arr)), 5),
                    "median": round(float(q50), 5),
                    "std": round(sd, 5),
                    "min": round(float(np.min(arr)), 5),
                    "max": round(float(np.max(arr)), 5),
                    "p25": round(float(q25), 5),
                    "p75": round(float(q75), 5),
                    "iqr": round(float(q75 - q25), 5),
                    "dist_shape": _classify_dist_shape(arr),
                })

    contrasts = [
        ("TP_vs_FP", "TP", "FP"),
        ("TP_vs_FN", "TP", "FN"),
        ("FP_vs_TN", "FP", "TN"),
        ("TP_vs_TN", "TP", "TN"),
        ("FP_vs_FN", "FP", "FN"),
    ]
    diff_rows = []
    for cname, g1, g2 in contrasts:
        pvals, tmp = [], []
        m1 = (val_df["outcome"] == g1).values
        m2 = (val_df["outcome"] == g2).values
        for col in feat_cols:
            a = val_df.loc[m1, col].dropna().values.astype(np.float64)
            b = val_df.loc[m2, col].dropna().values.astype(np.float64)
            ac = cent_df.loc[m1, col].dropna().values.astype(np.float64)
            bc = cent_df.loc[m2, col].dropna().values.astype(np.float64)
            d, ci_lo, ci_hi = _cohens_d_ci(a, b)
            d_w, _, _ = _cohens_d_ci(ac, bc)
            ov = _overlap_coef(a, b)
            if len(a) > 0 and len(b) > 0:
                u_stat, pval = mannwhitneyu(a, b, alternative="two-sided")
                auc = float(u_stat / (len(a) * len(b)))
                cliffs = 2.0 * auc - 1.0
            else:
                pval, auc, cliffs = 1.0, 0.5, 0.0
            pvals.append(float(pval))
            tmp.append({
                "scope": scope_name,
                "comparison": cname,
                "feature": col,
                "n_1": len(a),
                "n_2": len(b),
                "mean_1": round(float(np.mean(a)), 5) if len(a) else np.nan,
                "mean_2": round(float(np.mean(b)), 5) if len(b) else np.nan,
                "cohens_d": round(d, 4),
                "abs_cohens_d": round(abs(d), 4),
                "ci95_low": round(ci_lo, 4),
                "ci95_high": round(ci_hi, 4),
                "within_session_d": round(d_w, 4),
                "cliffs_delta": round(cliffs, 4),
                "mw_auc": round(auc, 4),
                "overlap_coef": round(ov, 4),
                "p_value": float(pval),
            })
        qvals = _bh_fdr(np.array(pvals))
        for r, qv in zip(tmp, qvals):
            r["fdr_q"] = float(qv)
        diff_rows.extend(tmp)

    df_diffs = pd.DataFrame(diff_rows).sort_values(["comparison", "abs_cohens_d"], ascending=[True, False])
    return pd.DataFrame(stat_rows), df_diffs


def _plot_effect_sizes(df_diffs: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=False)
    for ax, comp in zip(axes, ["TP_vs_FP", "TP_vs_FN", "FP_vs_TN"]):
        sub = df_diffs[df_diffs["comparison"] == comp].head(12).iloc[::-1]
        colors = ["#2b8cbe" if d >= 0 else "#d95f02" for d in sub["cohens_d"]]
        ax.barh(sub["feature"], sub["cohens_d"], color=colors, alpha=0.88)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"{comp} (Top 12 |d|)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Cohen's d")
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_top_distributions(df_contrib: pd.DataFrame, top_feats: List[str], out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    colors = {"TP": "#1b9e77", "FP": "#d95f02", "FN": "#7570b3", "TN": "#666666"}
    for ax, feat in zip(axes, top_feats[:6]):
        data = []
        labels = []
        cols = []
        for grp in ["TP", "FP", "FN", "TN"]:
            arr = df_contrib.loc[df_contrib["outcome"] == grp, f"val_{feat}"].dropna().values
            if len(arr) > 0:
                lo, hi = np.percentile(arr, [1, 99])
                data.append(np.clip(arr, lo, hi))
                labels.append(f"{grp}\n(n={len(arr)})")
                cols.append(colors[grp])
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)
        ax.set_title(feat, fontsize=10, fontweight="bold")
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_session_confounding(eda_l2: pd.DataFrame, eda_l3: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, eda, lbl in zip(axes, [eda_l2, eda_l3], ["L2 (47 Features)", "L3 Oracle (35 Features)"]):
        sub = eda.sort_values("eta2_session_within_domain", ascending=False).head(15).iloc[::-1]
        y = np.arange(len(sub))
        ax.barh(y - 0.18, sub["eta2_session"], height=0.35, label="Total Session eta^2", color="#e7298a", alpha=0.8)
        ax.barh(y + 0.18, sub["eta2_session_within_domain"], height=0.35, label="Within-Domain Session eta^2", color="#7570b3", alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["feature"], fontsize=8)
        ax.set_xlabel("Variance Explained (eta^2)")
        ax.set_title(f"{lbl}: Top Session-Confounded Features", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Session Identity / Recording-Condition Confounding Audit", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    l2_df = pd.read_csv(TABLES_DIR / "l2_shap_contributions.csv")
    l3_df = pd.read_csv(TABLES_DIR / "l3_shap_contributions.csv")
    c_df = pd.read_csv(TABLES_DIR / "l3_config_c_shap_contributions.csv")

    l2_feats = [c[4:] for c in l2_df.columns if c.startswith("val_")]
    l3_feats = [c[4:] for c in l3_df.columns if c.startswith("val_")]
    c_feats = [c[4:] for c in c_df.columns if c.startswith("val_")]

    # Investigation A
    eda_l2, dom_l2, sess_l2, mo_l2 = _run_investigation_a(l2_df, l2_feats, "gt_l2_state", "L2_E0_Baseline")
    eda_l3, dom_l3, sess_l3, mo_l3 = _run_investigation_a(l3_df, l3_feats, "final_frame", "L3_Oracle_E0_Baseline")
    eda_c, dom_c, sess_c, mo_c = _run_investigation_a(c_df, c_feats, "final_frame", "L3_ConfigC_E2E")

    eda_l2.to_csv(TABLES_DIR / "l2_dataset_eda.csv", index=False)
    eda_l3.to_csv(TABLES_DIR / "l3_dataset_eda.csv", index=False)
    eda_c.to_csv(TABLES_DIR / "l3_config_c_dataset_eda.csv", index=False)

    dom_l2.to_csv(TABLES_DIR / "l2_domain_distribution.csv", index=False)
    dom_l3.to_csv(TABLES_DIR / "l3_domain_distribution.csv", index=False)
    dom_c.to_csv(TABLES_DIR / "l3_config_c_domain_distribution.csv", index=False)

    sess_l2.to_csv(TABLES_DIR / "l2_session_distribution.csv", index=False)
    sess_l3.to_csv(TABLES_DIR / "l3_session_distribution.csv", index=False)
    sess_c.to_csv(TABLES_DIR / "l3_config_c_session_distribution.csv", index=False)

    pd.concat([mo_l2, mo_l3, mo_c], ignore_index=True).to_csv(TABLES_DIR / "missing_and_outlier_report.csv", index=False)

    # Investigation B
    stat_l2, diff_l2 = _run_investigation_b(l2_df, l2_feats, "L2_E0_Baseline")
    stat_l3, diff_l3 = _run_investigation_b(l3_df, l3_feats, "L3_Oracle_E0_Baseline")
    stat_c, diff_c = _run_investigation_b(c_df, c_feats, "L3_ConfigC_E2E")

    stat_l2.to_csv(TABLES_DIR / "l2_feature_by_prediction_class.csv", index=False)
    stat_l3.to_csv(TABLES_DIR / "l3_feature_by_prediction_class.csv", index=False)
    stat_c.to_csv(TABLES_DIR / "l3_config_c_feature_by_prediction_class.csv", index=False)

    diff_l2.to_csv(TABLES_DIR / "l2_ranked_error_differences.csv", index=False)
    diff_l3.to_csv(TABLES_DIR / "l3_ranked_error_differences.csv", index=False)
    diff_c.to_csv(TABLES_DIR / "l3_config_c_ranked_error_differences.csv", index=False)

    # Plots
    _plot_effect_sizes(diff_l2, PLOTS_DIR / "l2_tp_fp_fn_tn_effect_sizes.png", "L2 E0 Baseline: Feature Effect Sizes Across Outcomes")
    _plot_effect_sizes(diff_l3, PLOTS_DIR / "l3_oracle_tp_fp_fn_tn_effect_sizes.png", "L3 Oracle E0: Feature Effect Sizes Across Outcomes")
    _plot_effect_sizes(diff_c, PLOTS_DIR / "l3_config_c_tp_fp_fn_tn_effect_sizes.png", "L3 Config C E2E: Feature Effect Sizes Across Outcomes")

    top_l2 = diff_l2[diff_l2["comparison"] == "TP_vs_FP"].head(6)["feature"].tolist()
    top_l3 = diff_c[diff_c["comparison"] == "TP_vs_FP"].head(6)["feature"].tolist()
    _plot_top_distributions(l2_df, top_l2, PLOTS_DIR / "l2_feature_distributions_top.png", "L2 Top Discriminating Features (TP vs FP)")
    _plot_top_distributions(c_df, top_l3, PLOTS_DIR / "l3_feature_distributions_top.png", "L3 Config C Top Discriminating Features (TP vs FP)")
    _plot_session_confounding(eda_l2, eda_l3, PLOTS_DIR / "session_confounding_eta2_comparison.png")

    print("Step 2 complete: Investigation A & B tables and plots saved.")


if __name__ == "__main__":
    main()
