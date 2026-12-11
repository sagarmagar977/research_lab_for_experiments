"""
Phase 1 & 2 Step 2: L2 Chronological Neighbor Context, Annotation-Policy Audit,
FP/FN Root-Cause Categorization, and Domain-Separated Contact Sheets.

Strictly isolated under `experiments/l2_root_cause/`.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent
VIS_DIR = OUT_DIR / "visuals"
sys.path.insert(0, str(ROOT))

from experiments.fe_e1_e4.features_e1_e3 import (
    _count_text_lines,
    _detect_static_chrome_tokens,
    _load_session_ocr_meta,
)
from experiments.fe_e1_e4.features_e2_highres import (
    _grid_8x8_mad_stats,
    _ink_added_erased,
    _vertical_scroll_shift,
    build_or_load_highres_cache,
)


def _ssim_320(g1: np.ndarray, g2: np.ndarray) -> float:
    a, b = g1.ravel().astype(np.float32), g2.ravel().astype(np.float32)
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(np.var(a)), float(np.var(b))
    cov = float(np.mean((a - ma) * (b - mb)))
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    return float(np.clip(((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / max((ma * ma + mb * mb + c1) * (va + vb + c2), 1e-6), 0.0, 1.0))


def _top_k_contrib(row_c: np.ndarray, features: List[str], k: int = 3):
    pos_i = np.argsort(-row_c)[:k]
    neg_i = np.argsort(row_c)[:k]
    tp = "; ".join(f"{features[i]}({row_c[i]:+.3f})" for i in pos_i if row_c[i] > 0)
    tn = "; ".join(f"{features[i]}({row_c[i]:+.3f})" for i in neg_i if row_c[i] < 0)
    return tp, tn


def _classify_l2_fp(r: pd.Series) -> str:
    dom = str(r["domain_type"])
    p_ssim = float(r["prev_320_ssim"])
    n_ssim = float(r["next_320_ssim"])
    g_max = float(r["grid_8x8_max_mad_next"])
    g_p95 = float(r["grid_8x8_p95_mad_next"])
    scroll = float(r["vertical_scroll_shift_next"])
    ink_add = float(r["ink_added_prev"])
    ink_era = float(r["ink_erased_next"])
    chrome_f = float(r["static_chrome_token_frac"])
    act_toks = int(r["active_token_count"])
    pers2 = float(r["token_persistence_2step_fwd"])
    dt_gt_s = float(r["nearest_gt_state_dt_sec"])
    ssim_gt_s = float(r["nearest_gt_state_ssim_320"])
    n_dt = float(r["next_dt_sec"])
    n_tok_add = float(r["next_tokens_added"])
    p_lay = float(r["prev_d_layout_iou"])

    # 1. Redundant / near-duplicate of adjacent GT state (checked first so twins right before a slide/board change aren't mislabelled as wipes)
    if dt_gt_s <= 5.0 and ssim_gt_s >= 0.95:
        return "Redundant / Near-Duplicate of GT State"
    # 2. Non-educational B-roll / intro / transition wipe
    if n_ssim < 0.55 or (act_toks <= 2 and float(r["foreground_ink_ratio"]) < 0.015):
        return "Non-Educational B-Roll / Transition Wipe"
    # 3. Scrolling / viewport movement
    if scroll >= 0.12 or (p_lay >= 0.25 and ink_era < 0.30 and float(r["prev_tokens_removed"]) <= 5):
        return "Scrolling / Viewport Movement"
    # 4. Cursor / minor UI / static-chrome activity
    if p_ssim >= 0.97 and n_ssim >= 0.97 and g_max >= 0.03 and g_p95 < 0.025 and chrome_f >= 0.55:
        return "Cursor / Minor UI / Static-Chrome Activity"
    # 5. Redundant / near-duplicate (slightly looser similarity)
    if dt_gt_s <= 5.0 and ssim_gt_s >= 0.93:
        return "Redundant / Near-Duplicate of GT State"
    # 5. Domain-specific incomplete/unsettled states
    if dom == "Coding" and (pers2 < 0.75 or n_tok_add >= 2 or g_p95 >= 0.015):
        return "Incomplete Typing / Unsettled Code Edit"
    if dom == "Math" and (ink_add > 0.03 or g_max >= 0.03 or n_dt <= 1.0):
        return "Incomplete Math Writing / Mid-Derivation"
    if dom == "Slides" and (n_tok_add >= 2 or n_ssim < 0.92):
        return "Slide Animation / Incremental Reveal"
    # 6. Static non-state frame
    if p_ssim >= 0.95 and n_ssim >= 0.95 and dt_gt_s > 5.0:
        return "Static Interface / Paused Non-State"
    return "Uncertain / Mixed"


def _classify_l2_fn(r: pd.Series) -> str:
    n_dt = float(r["next_dt_sec"])
    n_ssim = float(r["next_320_ssim"])
    lap_q = float(r["lap_causal_quantile"])
    act_toks = int(r["active_token_count"])
    if n_dt <= 1.5 and n_ssim < 0.85:
        return "Short-Dwell State Before Wipe/Cut"
    if n_dt <= 1.5:
        return "Short-Dwell Settled State (next_dt<=1.5s)"
    if lap_q < 0.25:
        return "Low Relative Sharpness (lap_causal_quantile<0.25)"
    if act_toks <= 5:
        return "Sparse Active OCR / Handwritten Math"
    return "Other / Borderline Margin"


def _render_domain_contact_sheet(
    df_dom: pd.DataFrame,
    out_path: Path,
    title: str,
) -> None:
    fp_sub = df_dom[df_dom["l2_group"] == "FP"].sort_values(["propagated_to_l3_fp", "pred_l2_prob"], ascending=[False, False])
    fp_pick = fp_sub.groupby("l2_fp_category", group_keys=False).head(1).head(6)
    tp_pick = df_dom[df_dom["l2_group"] == "TP"].sort_values("pred_l2_prob", ascending=False).head(2)
    fn_pick = df_dom[df_dom["l2_group"] == "FN"].sort_values(["is_lost_l3_final", "pred_l2_prob"], ascending=[False, True]).head(2)
    tn_pick = df_dom[df_dom["l2_group"] == "TN"].sort_values("pred_l2_prob", ascending=True).head(2)
    sample = pd.concat([fp_pick, tp_pick, fn_pick, tn_pick], ignore_index=True)

    panel_w, panel_h = 360, 202
    header_h = 38
    row_h = panel_h + header_h + 8
    canvas = Image.new("RGB", (panel_w * 3 + 24, 44 + len(sample) * row_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), title, fill=(240, 240, 245))

    y = 44
    for _, r in sample.iterrows():
        sid, fn = r["session_id"], r["frame_filename"]
        grp = r["l2_group"]
        extra = r["l2_fp_category"] if grp == "FP" else (r["l2_fn_reason"] if grp == "FN" else grp)
        tag = " [PROP->L3_FP]" if int(r["propagated_to_l3_fp"]) == 1 else (" [LOST_L3_FINAL]" if int(r["is_lost_l3_final"]) == 1 else "")
        hdr = f"[{grp}{tag}] {sid} | t={r['timestamp_sec']:.0f}s | p={r['pred_l2_prob']:.3f} (th={r['th_l2']:.3f}) | {extra}"
        hdr_col = (255, 130, 100) if grp == "FP" else ((255, 220, 90) if grp == "FN" else ((120, 240, 150) if grp == "TP" else (170, 180, 210)))
        draw.text((10, y + 2), hdr[:130], fill=hdr_col)
        sub_h = f"Top+: {str(r['top3_pos_contrib'])[:62]} | Top-: {str(r['top3_neg_contrib'])[:58]}"
        draw.text((10, y + 18), sub_h, fill=(185, 215, 245))

        for p_idx, (lbl, p_fn) in enumerate([("PREV L1", r["prev_l1_filename"]), ("TARGET", fn), ("NEXT L1", r["next_l1_filename"])]):
            x = 8 + p_idx * (panel_w + 4)
            py = y + header_h
            img_p = ROOT / "sessions" / sid / "candidate_frames" / str(p_fn) if p_fn else None
            if img_p and img_p.is_file():
                im = Image.open(img_p).convert("RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x, py))
            else:
                draw.rectangle([x, py, x + panel_w, py + panel_h], fill=(45, 45, 52))
            bcol = hdr_col if p_idx == 1 else (90, 90, 100)
            draw.rectangle([x, py, x + panel_w - 1, py + panel_h - 1], outline=bcol, width=2)
            draw.rectangle([x + 2, py + 2, x + 150, py + 20], fill=(0, 0, 0))
            draw.text((x + 5, py + 4), f"{lbl}: {p_fn}", fill=(255, 255, 255))
        y += row_h
    canvas.save(out_path, optimize=True)


def main():
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT_DIR / "l2_oof_enriched_4512.csv")
    df_sess = pd.read_csv(OUT_DIR / "l2_session_error_analysis.csv")
    npz = np.load(OUT_DIR / "l2_tree_contributions_4512x47.npz", allow_pickle=False)
    feats = npz["features"].tolist()
    contrib = npz["contributions"]

    # Compute neighbor & visual diagnostic context from read-only caches
    extra_rows = []
    for sid, grp in df.groupby("session_id", sort=False):
        fns = grp["frame_filename"].tolist()
        ts = grp["timestamp_sec"].values.astype(float)
        gt_s = grp["state_frame"].values.astype(int)
        gt_f = grp["gt_final"].values.astype(int)

        meta_map = _load_session_ocr_meta(sid)
        recs = [meta_map.get(fn, {}) for fn in fns]
        static_toks = _detect_static_chrome_tokens(recs)
        tok_sets = [set(r.get("tokens", [])) for r in recs]
        act_sets = [t - static_toks for t in tok_sets]
        line_info = [_count_text_lines(r.get("bboxes", [])) for r in recs]

        hr, st_hr = build_or_load_highres_cache(sid, fns)
        assert st_hr["cache_hit"], f"Expected cache hit for {sid}"
        grays, norms, edges, inks = hr["gray"], hr["norm"], hr["edge"], hr["ink"]
        n = len(fns)

        gt_state_idxs = [i for i, v in enumerate(gt_s) if v == 1]
        gt_final_idxs = [i for i, v in enumerate(gt_f) if v == 1]

        for i in range(n):
            row_idx = grp.index[i]
            p_ssim = _ssim_320(grays[i - 1], grays[i]) if i > 0 else 1.0
            n_ssim = _ssim_320(grays[i], grays[i + 1]) if i + 1 < n else 1.0
            if i + 1 < n:
                g_max, g_p95, _ = _grid_8x8_mad_stats(norms[i], norms[i + 1])
                scroll = _vertical_scroll_shift(edges[i], edges[i + 1])
                _, ink_era = _ink_added_erased(inks[i], inks[i + 1])
            else:
                g_max, g_p95, scroll, ink_era = 0.0, 0.0, 0.0, 1.0
            ink_add, _ = _ink_added_erased(inks[i - 1], inks[i]) if i > 0 else (0.0, 0.0)

            chrome_frac = float(len(tok_sets[i] & static_toks) / max(1, len(tok_sets[i]))) if tok_sets[i] else 0.0
            added = (act_sets[i] - act_sets[i - 1]) if i > 0 else act_sets[i]
            if added and i + 1 < n:
                surv = len(added & act_sets[i + 1] & act_sets[i + 2]) if i + 2 < n else len(added & act_sets[i + 1])
                pers2 = float(surv / len(added))
            else:
                pers2 = 1.0 if i + 1 == n else 0.0

            d_lines_prev = float(line_info[i][0] - line_info[i - 1][0]) if i > 0 else 0.0
            d_lines_next = float(line_info[i + 1][0] - line_info[i][0]) if i + 1 < n else 0.0

            if gt_state_idxs:
                ns_i = min(gt_state_idxs, key=lambda j: abs(ts[i] - ts[j]))
                dt_gt_s = abs(ts[i] - ts[ns_i])
                ssim_gt_s = _ssim_320(grays[i], grays[ns_i])
            else:
                dt_gt_s, ssim_gt_s = 9999.0, 0.0

            dt_gt_f = min((abs(ts[i] - ts[j]) for j in gt_final_idxs), default=9999.0)
            tp_c, tn_c = _top_k_contrib(contrib[row_idx], feats, k=3)

            extra_rows.append({
                "orig_l2_row_idx": int(grp["orig_l2_row_idx"].iloc[i]),
                "prev_l1_filename": fns[i - 1] if i > 0 else "",
                "next_l1_filename": fns[i + 1] if i + 1 < n else "",
                "prev_320_ssim": round(p_ssim, 4),
                "next_320_ssim": round(n_ssim, 4),
                "grid_8x8_max_mad_next": round(g_max, 4),
                "grid_8x8_p95_mad_next": round(g_p95, 4),
                "vertical_scroll_shift_next": round(scroll, 4),
                "ink_added_prev": round(ink_add, 4),
                "ink_erased_next": round(ink_era, 4),
                "static_chrome_token_frac": round(chrome_frac, 4),
                "active_token_count": len(act_sets[i]),
                "token_persistence_2step_fwd": round(pers2, 4),
                "delta_lines_prev": d_lines_prev,
                "delta_lines_next": d_lines_next,
                "nearest_gt_state_dt_sec": round(dt_gt_s, 2),
                "nearest_gt_state_ssim_320": round(ssim_gt_s, 4),
                "nearest_gt_final_dt_sec": round(dt_gt_f, 2),
                "top3_pos_contrib": tp_c,
                "top3_neg_contrib": tn_c,
            })

    df_extra = pd.DataFrame(extra_rows)
    df_full = df.merge(df_extra, on="orig_l2_row_idx", how="inner")
    assert len(df_full) == 4512

    # Categorize FPs & flag potential annotation ambiguity separately
    fp_df = df_full[df_full["l2_group"] == "FP"].copy()
    fp_df["l2_fp_category"] = fp_df.apply(_classify_l2_fp, axis=1)
    fp_df["possible_annotation_ambiguity"] = (
        (fp_df["nearest_gt_state_dt_sec"] <= 3.0)
        & (fp_df["nearest_gt_state_ssim_320"] >= 0.96)
        & (fp_df["next_dt_sec"] >= 2.0)
        & (fp_df["token_persistence_2step_fwd"] >= 0.85)
    ).astype(int)
    assert len(fp_df) == 1652
    fp_df.to_csv(OUT_DIR / "l2_frame_review.csv", index=False)

    # Categorize FNs
    fn_df = df_full[df_full["l2_group"] == "FN"].copy()
    fn_df["l2_fn_reason"] = fn_df.apply(_classify_l2_fn, axis=1)
    assert len(fn_df) == 145
    fn_df.to_csv(OUT_DIR / "l2_fn_frame_review.csv", index=False)

    # Root-cause summary table
    cat_rows = []
    for cat, g in fp_df.groupby("l2_fp_category"):
        rec = {
            "l2_fp_category": cat,
            "count": len(g),
            "pct_of_l2_fp": round(100.0 * len(g) / len(fp_df), 2),
            "propagated_to_l3_fp": int(g["propagated_to_l3_fp"].sum()),
            "prop_rate_pct": round(100.0 * float(g["propagated_to_l3_fp"].mean()), 1),
            "possible_annotation_ambiguity": int(g["possible_annotation_ambiguity"].sum()),
        }
        for dom in ["Slides", "Math", "Coding"]:
            dc = int((g["domain_type"] == dom).sum())
            dt = max(1, int((fp_df["domain_type"] == dom).sum()))
            rec[f"{dom.lower()}_count"] = dc
            rec[f"{dom.lower()}_pct"] = round(100.0 * dc / dt, 2)
        cat_rows.append(rec)
    pd.DataFrame(cat_rows).sort_values("count", ascending=False).to_csv(OUT_DIR / "l2_fp_root_causes.csv", index=False)

    # Merge categories back into df_full for contact sheet rendering
    df_full = df_full.merge(fp_df[["orig_l2_row_idx", "l2_fp_category", "possible_annotation_ambiguity"]], on="orig_l2_row_idx", how="left")
    df_full = df_full.merge(fn_df[["orig_l2_row_idx", "l2_fn_reason"]], on="orig_l2_row_idx", how="left")

    for dom in ["Coding", "Math", "Slides"]:
        _render_domain_contact_sheet(
            df_full[df_full["domain_type"] == dom],
            VIS_DIR / f"contact_sheet_l2_{dom.lower()}_fp_tp_fn_tn.png",
            f"L2 Audit ({dom}): FP / TP / FN / TN with Chronological L1 Neighbors",
        )

    # Distribution & session breakdown plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    s_sorted = df_sess.sort_values("fp", ascending=True)
    y_pos = np.arange(len(s_sorted))
    filtered_l3 = s_sorted["fp"] - s_sorted["fp_propagated_to_l3"]
    ax1.barh(y_pos, s_sorted["fp_propagated_to_l3"], label="Propagated to L3 FP (567)", color="#d95f02")
    ax1.barh(y_pos, filtered_l3, left=s_sorted["fp_propagated_to_l3"], label="Filtered Out by L3 (1,085)", color="#7570b3")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{s} ({d[0]}) [lost:{l}]" for s, d, l in zip(s_sorted["session_id"], s_sorted["domain_type"], s_sorted["lost_l3_finals"])], fontsize=7.5)
    ax1.set_xlabel("L2 False Positives (Total = 1,652)")
    ax1.set_title("Per-Session L2 FPs & Lost L3 Finals")
    ax1.legend(fontsize=8)

    for grp, col in [("TP", "#1b9e77"), ("FP", "#d95f02"), ("FN", "#e7298a"), ("TN", "#7570b3")]:
        sub = df_full[df_full["l2_group"] == grp]
        margin = sub["pred_l2_prob"].values - sub["th_l2"].values
        ax2.hist(margin, bins=25, alpha=0.45, density=True, label=f"{grp} (n={len(sub)})", color=col)
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.2, label="th_l2")
    ax2.set_xlabel("L2 Probability Margin (pred_l2_prob - th_l2)")
    ax2.set_ylabel("Density")
    ax2.set_title("E0 L2 OOF Probability Margin Distribution")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(VIS_DIR / "l2_distributions_and_session_breakdown.png", dpi=150)
    plt.close(fig)

    print("Step 2 L2 visual & taxonomy complete.")


if __name__ == "__main__":
    main()

