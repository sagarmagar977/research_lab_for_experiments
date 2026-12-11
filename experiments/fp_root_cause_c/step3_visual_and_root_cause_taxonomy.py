"""
Step 3: Chronological Neighbor Context, Visual Inspection Dataset,
Contact Sheets, Distribution Plots, and Root-Cause Categorization.

Strictly isolated under `experiments/fp_root_cause_c/`.
"""

from pathlib import Path
import sys
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent
VIS_DIR = OUT_DIR / "visuals"
sys.path.insert(0, str(ROOT))

from experiments.fe_e1_e4.features_e2_highres import build_or_load_highres_cache


def _compute_320_ssim(g1: np.ndarray, g2: np.ndarray) -> float:
    a = g1.ravel().astype(np.float32)
    b = g2.ravel().astype(np.float32)
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(np.var(a)), float(np.var(b))
    cov = float(np.mean((a - ma) * (b - mb)))
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    num = (2.0 * ma * mb + c1) * (2.0 * cov + c2)
    den = (ma * ma + mb * mb + c1) * (va + vb + c2)
    return float(np.clip(num / max(den, 1e-6), 0.0, 1.0))


def _top_k_contributors(contrib_row: np.ndarray, features: List[str], k: int = 3):
    pos_idx = np.argsort(-contrib_row)[:k]
    neg_idx = np.argsort(contrib_row)[:k]
    top_pos = "; ".join(f"{features[i]}({contrib_row[i]:+.3f})" for i in pos_idx if contrib_row[i] > 0)
    top_neg = "; ".join(f"{features[i]}({contrib_row[i]:+.3f})" for i in neg_idx if contrib_row[i] < 0)
    return top_pos, top_neg


def _classify_fp(row: pd.Series) -> str:
    gt_l2 = int(row["gt_l2_state"])
    dt_gt = float(row["nearest_gt_final_dt_sec"])
    ssim_gt = float(row["nearest_gt_final_ssim_320"])
    vis_fwd = float(row["visual_containment_fwd_ink"])
    n_ssim = float(row["next_state_d_ssim"])
    n_act_ocr = float(row["next_state_active_ocr_loss"])
    ink_era = float(row["ink_erased_next_state"])
    g_max = float(row["next_state_grid_max_mad"])
    g_p95 = float(row["next_state_grid_p95_mad"])
    n_lay = float(row["next_state_layout_iou_dist"])
    margin = float(row["prob_margin"])

    # 1. Redundant / near-duplicate of a nearby GT final keyframe
    if dt_gt <= 8.0 and ssim_gt >= 0.88:
        return "Redundant / Near-Duplicate of GT Final"
    if vis_fwd >= 0.90 and n_ssim < 0.06:
        return "Redundant / Content Preserved Later"

    # 2. Scrolling / viewport shift
    if n_ssim >= 0.12 and n_lay >= 0.25 and ink_era < 0.30:
        return "Scrolling / Viewport Shift"

    # 3. Upstream L2 background leakage (gt_l2_state == 0)
    if gt_l2 == 0:
        if n_act_ocr < 0.08 and g_max >= 0.05 and g_p95 < 0.04:
            return "UI / Chrome / Cursor Noise (L2 FP)"
        if n_ssim >= 0.06 or ink_era >= 0.18 or float(row["next_state_ocr_loss"]) >= 0.15:
            return "Transient / Incomplete State (L2 FP)"
        return "Upstream L2 Background Other (L2 FP)"

    # 4. Genuine GT intermediate state (gt_l2_state == 1) over-selected by L3
    if vis_fwd >= 0.80:
        return "Valid Intermediate State (Preserved Later)"
    if ink_era >= 0.25 or vis_fwd < 0.70:
        return "Disappearing / Unrecovered Intermediate Step"
    if margin < 0.05:
        return "Borderline Threshold / Calibration"
    return "Uncertain / Mixed"


def _render_neighbor_contact_sheet(
    rows_df: pd.DataFrame,
    oof_lookup: Dict[tuple, Dict],
    out_path: Path,
    title: str,
    max_rows: int = 10,
) -> None:
    sample = rows_df.head(max_rows)
    if sample.empty:
        return
    panel_w, panel_h = 360, 202
    header_h = 38
    row_h = panel_h + header_h + 8
    canvas_w = panel_w * 3 + 24
    canvas_h = 44 + len(sample) * row_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), title, fill=(240, 240, 245))

    y = 44
    for _, r in sample.iterrows():
        sid = r["session_id"]
        fn = r["frame_filename"]
        prev_fn = r.get("prev_l1_filename", "")
        next_fn = r.get("next_l1_filename", "")
        gt_l2 = int(r["gt_l2_state"])
        cat = str(r.get("root_cause_category", r.get("l3_group", "")))
        hdr = (
            f"{sid} | t={r['timestamp_sec']:.0f}s | p={r['pred_l3_prob']:.3f} (th={r['th_l3']:.3f}) "
            f"| GT_L2={gt_l2} | {cat}"
        )
        draw.text((10, y + 2), hdr[:130], fill=(255, 220, 120))
        sub_hdr = f"Top+: {str(r.get('top3_pos_contrib', ''))[:125]}"
        draw.text((10, y + 18), sub_hdr, fill=(170, 220, 255))

        for p_idx, (lbl, p_fn) in enumerate([("PREV L1", prev_fn), ("TARGET", fn), ("NEXT L1", next_fn)]):
            x = 8 + p_idx * (panel_w + 4)
            py = y + header_h
            img_p = ROOT / "sessions" / sid / "candidate_frames" / str(p_fn) if p_fn else None
            if img_p and img_p.is_file():
                im = Image.open(img_p).convert("RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x, py))
            else:
                draw.rectangle([x, py, x + panel_w, py + panel_h], fill=(45, 45, 52))
            border_col = (230, 80, 80) if p_idx == 1 else (90, 90, 100)
            draw.rectangle([x, py, x + panel_w - 1, py + panel_h - 1], outline=border_col, width=2)
            draw.rectangle([x + 2, py + 2, x + 150, py + 20], fill=(0, 0, 0))
            draw.text((x + 5, py + 4), f"{lbl}: {p_fn}", fill=(255, 255, 255))
        y += row_h

    canvas.save(out_path, optimize=True)


def _render_distribution_plots(df_l3: pd.DataFrame, df_sess: pd.DataFrame) -> None:
    # 1. Top-12 feature distributions across TP, FP, FN_in_L3, TN_in_L3
    top_feats = [
        "ink_erased_next_state", "visual_containment_fwd_ink",
        "next_state_conf_weighted_ocr_loss", "next_state_active_ocr_loss",
        "win5s_ink_erased", "next_state_grid_max_mad",
        "next_state_grid_p95_mad", "next_state_ocr_loss",
        "next_state_d_ssim", "win5s_d_ssim",
        "max_fwd_ssim", "max_fwd_ocr_containment",
    ]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    groups = ["TP", "FP", "FN_in_L3", "TN_in_L3"]
    for ax, feat in zip(axes.ravel(), top_feats):
        data = [df_l3.loc[df_l3["l3_group"] == g, feat].dropna().values for g in groups]
        ax.boxplot(data, tick_labels=["TP", "FP", "FN", "TN"], showfliers=False)
        ax.set_title(feat, fontsize=9)
        ax.tick_params(labelsize=8)
    plt.suptitle("Configuration C: Feature Distributions Across TP / FP / FN_in_L3 / TN_in_L3", fontsize=12)
    plt.tight_layout()
    plt.savefig(VIS_DIR / "feature_distributions_fp_tp_tn_fn.png", dpi=150)
    plt.close(fig)

    # 2. Per-session FP breakdown + probability margin histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    s_sorted = df_sess.sort_values("fp", ascending=True)
    y_pos = np.arange(len(s_sorted))
    ax1.barh(y_pos, s_sorted["fp_from_upstream_l2_bg"], label="Upstream L2 FP (GT_L2=0)", color="#d95f02")
    ax1.barh(y_pos, s_sorted["fp_from_gt_interm_state"], left=s_sorted["fp_from_upstream_l2_bg"], label="GT Interm. State (GT_L2=1)", color="#7570b3")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{s} ({d[0]})" for s, d in zip(s_sorted["session_id"], s_sorted["domain_type"])], fontsize=8)
    ax1.set_xlabel("False Positives (Total = 668)")
    ax1.set_title("Per-Session FP Concentration by Upstream L2 Status")
    ax1.legend(fontsize=8)

    for grp, col in [("TP", "#1b9e77"), ("FP", "#d95f02"), ("TN_in_L3", "#7570b3")]:
        sub = df_l3[df_l3["l3_group"] == grp]
        margin = sub["pred_l3_prob"].values - sub["th_l3"].values
        ax2.hist(margin, bins=25, alpha=0.5, density=True, label=f"{grp} (n={len(sub)})", color=col)
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.2, label="Decision Boundary (th_l3)")
    ax2.set_xlabel("Probability Margin (pred_l3_prob - th_l3)")
    ax2.set_ylabel("Density")
    ax2.set_title("OOF Probability Margin Distribution")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(VIS_DIR / "probability_and_session_fp_breakdown.png", dpi=150)
    plt.close(fig)


def main():
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    df_oof = pd.read_csv(OUT_DIR / "oof_predictions_4512.csv")
    df_l3 = pd.read_csv(OUT_DIR / "l3_feature_matrix_2613x51.csv")
    df_sess = pd.read_csv(OUT_DIR / "session_error_analysis.csv")
    npz = np.load(OUT_DIR / "l3_tree_contributions_2613x51.npz", allow_pickle=False)
    features = npz["features"].tolist()
    contrib = npz["contributions"]

    # Build L1 chronological neighbor lookup & 320x180 highres lookup
    l1_neighbors = {}
    hr_bundles = {}
    hr_idx_map = {}
    gt_final_info = {}

    for sid, grp in df_oof.sort_values("chronological_idx").groupby("session_id", sort=False):
        fns = grp["frame_filename"].tolist()
        ts = grp["timestamp_sec"].tolist()
        gt_f = grp["gt_final"].tolist()
        hr, _ = build_or_load_highres_cache(sid, fns)
        hr_bundles[sid] = hr
        hr_idx_map[sid] = {fn: i for i, fn in enumerate(fns)}
        gt_final_info[sid] = [(fn, t) for fn, t, g in zip(fns, ts, gt_f) if g == 1]

        for i, fn in enumerate(fns):
            l1_neighbors[(sid, fn)] = {
                "prev_l1_filename": fns[i - 1] if i > 0 else "",
                "prev_l1_ts": ts[i - 1] if i > 0 else np.nan,
                "next_l1_filename": fns[i + 1] if i + 1 < len(fns) else "",
                "next_l1_ts": ts[i + 1] if i + 1 < len(fns) else np.nan,
            }

    # Build predicted L2 state neighbor lookup
    l2_state_neighbors = {}
    for sid, grp in df_l3.sort_values("chronological_idx").groupby("session_id", sort=False):
        fns = grp["frame_filename"].tolist()
        for i, fn in enumerate(fns):
            l2_state_neighbors[(sid, fn)] = {
                "prev_pred_state_fn": fns[i - 1] if i > 0 else "",
                "next_pred_state_fn": fns[i + 1] if i + 1 < len(fns) else "",
            }

    # Enrich all 2,613 L3 rows with neighbor context, nearest GT final, and top-3 +/- contributions
    l3_extra = []
    for idx_row, r in df_l3.iterrows():
        sid, fn, t_sec = r["session_id"], r["frame_filename"], float(r["timestamp_sec"])
        nb1 = l1_neighbors[(sid, fn)]
        nb2 = l2_state_neighbors[(sid, fn)]
        top_pos, top_neg = _top_k_contributors(contrib[idx_row], features, k=3)

        gt_list = gt_final_info.get(sid, [])
        if gt_list:
            best_fn, best_dt = min(((gfn, abs(t_sec - gt_t)) for gfn, gt_t in gt_list), key=lambda x: x[1])
            g_gray_curr = hr_bundles[sid]["gray"][hr_idx_map[sid][fn]]
            g_gray_gt = hr_bundles[sid]["gray"][hr_idx_map[sid][best_fn]]
            ssim_gt = _compute_320_ssim(g_gray_curr, g_gray_gt)
        else:
            best_fn, best_dt, ssim_gt = "", 9999.0, 0.0

        l3_extra.append({
            **nb1,
            **nb2,
            "prob_margin": round(float(r["pred_l3_prob"] - r["th_l3"]), 5),
            "nearest_gt_final_fn": best_fn,
            "nearest_gt_final_dt_sec": round(float(best_dt), 2),
            "nearest_gt_final_ssim_320": round(float(ssim_gt), 4),
            "top3_pos_contrib": top_pos,
            "top3_neg_contrib": top_neg,
        })

    df_l3_full = pd.concat([df_l3.reset_index(drop=True), pd.DataFrame(l3_extra)], axis=1)

    # FP review (all 668)
    fp_df = df_l3_full[df_l3_full["l3_group"] == "FP"].copy()
    fp_df["root_cause_category"] = fp_df.apply(_classify_fp, axis=1)
    assert len(fp_df) == 668
    fp_df.to_csv(OUT_DIR / "fp_frame_review.csv", index=False)

    # Category summary (counts & percentages overall + per domain)
    cat_rows = []
    for cat, g in fp_df.groupby("root_cause_category"):
        row = {"root_cause_category": cat, "count": len(g), "pct_of_fp": round(100.0 * len(g) / len(fp_df), 2)}
        for dom in ["Slides", "Math", "Coding"]:
            d_cnt = int((g["domain_type"] == dom).sum())
            d_tot = max(1, int((fp_df["domain_type"] == dom).sum()))
            row[f"{dom.lower()}_count"] = d_cnt
            row[f"{dom.lower()}_pct"] = round(100.0 * d_cnt / d_tot, 2)
        cat_rows.append(row)
    pd.DataFrame(cat_rows).sort_values("count", ascending=False).to_csv(OUT_DIR / "fp_root_cause_categories.csv", index=False)

    # FN review (all 89: 26 dropped by L2 + 63 rejected by L3)
    fn_oof = df_oof[df_oof["e2e_group"] == "FN"].copy()
    fn_l3_map = df_l3_full[df_l3_full["l3_group"] == "FN_in_L3"].set_index("orig_l2_row_idx")
    fn_rows = []
    for _, r in fn_oof.iterrows():
        oid = int(r["orig_l2_row_idx"])
        sid, fn = r["session_id"], r["frame_filename"]
        nb1 = l1_neighbors[(sid, fn)]
        rec = dict(r)
        rec.update(nb1)
        if oid in fn_l3_map.index:
            m = fn_l3_map.loc[oid]
            rec["top3_pos_contrib"] = m["top3_pos_contrib"]
            rec["top3_neg_contrib"] = m["top3_neg_contrib"]
            rec["ink_erased_next_state"] = m["ink_erased_next_state"]
            rec["visual_containment_fwd_ink"] = m["visual_containment_fwd_ink"]
            rec["next_state_ocr_loss"] = m["next_state_ocr_loss"]
            rec["next_state_d_ssim"] = m["next_state_d_ssim"]
        else:
            rec["top3_pos_contrib"] = "DROPPED_AT_L2"
            rec["top3_neg_contrib"] = "DROPPED_AT_L2"
        fn_rows.append(rec)
    fn_df = pd.DataFrame(fn_rows)
    assert len(fn_df) == 89
    fn_df.to_csv(OUT_DIR / "fn_frame_review.csv", index=False)

    # Unified visual_inspection_dataset.csv (668 FP + 305 TP + 89 FN + 168 TN sample = 1,230)
    tp_df = df_l3_full[df_l3_full["l3_group"] == "TP"].copy()
    tp_df["root_cause_category"] = "TP"
    tn_l3_sample = df_l3_full[df_l3_full["l3_group"] == "TN_in_L3"].groupby("session_id", group_keys=False).head(4).copy()
    tn_l3_sample["root_cause_category"] = "TN_rejected_by_L3"
    vis_df = pd.concat([fp_df, tp_df, tn_l3_sample], ignore_index=True)
    vis_df.to_csv(OUT_DIR / "visual_inspection_dataset.csv", index=False)

    # Generate plots & contact sheets
    _render_distribution_plots(df_l3, df_sess)
    oof_lk = {(r["session_id"], r["frame_filename"]): dict(r) for _, r in df_oof.iterrows()}

    for dom, out_name in [
        ("Coding", "contact_sheet_fp_coding_neighbors.png"),
        ("Math", "contact_sheet_fp_math_neighbors.png"),
        ("Slides", "contact_sheet_fp_slides_neighbors.png"),
    ]:
        sub_fp = fp_df[fp_df["domain_type"] == dom].sort_values(["root_cause_category", "pred_l3_prob"], ascending=[True, False])
        # Pick diverse sessions & categories
        picked = sub_fp.groupby("root_cause_category", group_keys=False).head(2).head(10)
        _render_neighbor_contact_sheet(picked, oof_lk, VIS_DIR / out_name, f"Configuration C False Positives: {dom} (Prev L1 | Target FP | Next L1)", max_rows=10)

    tp_samp = tp_df.groupby("domain_type", group_keys=False).head(2)
    fn_l3_df = df_l3_full[df_l3_full["l3_group"] == "FN_in_L3"].copy()
    fn_l3_df["root_cause_category"] = "FN_rejected_by_L3"
    fn_samp = fn_l3_df.groupby("domain_type", group_keys=False).head(2)
    _render_neighbor_contact_sheet(pd.concat([tp_samp, fn_samp], ignore_index=True), oof_lk, VIS_DIR / "contact_sheet_tp_and_fn_samples.png", "Configuration C Reference Samples: True Positives & False Negatives", max_rows=12)

    print("Step 3 complete: review CSVs, category table, distribution plots, and contact sheets generated.")


if __name__ == "__main__":
    main()
