import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
OUT_DIR = ROOT / "scratch" / "l2_supervised_pilot"


def load_text_snippets():
    snippets = {}
    for s in [
        "slides_AA",
        "linear_algebra_session",
        "matrix-sesson",
        "MATH-SESSION",
        "math_test_frames",
        "CODING_SESSION",
        "coding_test_frames_l1_curated",
    ]:
        fc = json.loads((ROOT / "sessions" / s / "level2" / "features_cache.json").read_text(encoding="utf-8"))
        for f in fc["frames"]:
            txt = " ".join(f.get("tokens", []))[:90]
            snippets[f"{s}/{f['filename']}"] = txt
    return snippets


def main():
    df = pd.read_csv(OUT_DIR / "frame_predictions.csv")
    full_df = pd.read_csv(OUT_DIR / "pilot_dataset.csv")
    snippets = load_text_snippets()
    df["text_snippet"] = df["uid"].map(snippets)
    for col in ["prev_d_ocr_jaccard", "next_d_ssim", "cum_tokens_added", "max_fwd_ocr_pres_in_group", "is_last_in_group"]:
        df[col] = full_df[col]

    # Key score columns
    cols_show = [
        "uid",
        "group_id",
        "pos_in_group",
        "group_len",
        "timestamp_str",
        "role_type",
        "num_tokens",
        "prev_d_ssim",
        "next_dt_sec",
        "cum_tokens_added",
        "prob_bin_XGB_CausalCompact",
        "prob_bin_GRU_Uni_CausalCompact",
        "prob_bin_GRU_Bi_CausalCompact",
        "prob_bin_GRU_Bi_OfflineCompact",
        "loso_prob_bin_XGB_CausalCompact",
        "loso_prob_bin_GRU_CausalCompact",
        "loso_prob_bin_GRU_CausalCompact_BiDir",
        "loso_prob_bin_GRU_OfflineCompact",
        "text_snippet",
    ]
    cols_show = [c for c in cols_show if c in df.columns]

    print("=== 1. REPRESENTATIVE INTERMEDIATE MATH STATE FRAMES (MATH-SESSION) ===")
    math_states = df[(df["session"] == "MATH-SESSION") & (df["role_type"] == "state")].head(6)
    print(math_states[cols_show].to_string(index=False))

    print("\n=== 2. REPRESENTATIVE COMPLETED EQUATION / FINAL FRAMES (linear_algebra_session & MATH-SESSION) ===")
    finals = df[df["role_type"] == "final"].loc[
        lambda x: x["session"].isin(["linear_algebra_session", "MATH-SESSION"])
    ].head(6)
    print(finals[cols_show].to_string(index=False))

    print("\n=== 3. REPRESENTATIVE CODING MILESTONES (CODING_SESSION & coding_test_frames_l1_curated) ===")
    coding_gt = df[(df["domain"] == "Coding") & (df["y_bin"] == 1)].head(8)
    print(coding_gt[cols_show].to_string(index=False))

    print("\n=== 4. IN-SAMPLE HARDEST MISSED HUMAN KEYFRAMES (Causal Uni-GRU) ===")
    fn_uni = df[df["y_bin"] == 1].sort_values("prob_bin_GRU_Uni_CausalCompact").head(6)
    print(fn_uni[cols_show].to_string(index=False))

    print("\n=== 5. IN-SAMPLE FALSE POSITIVES / POPUP OR JITTER (Causal Uni-GRU) ===")
    fp_uni = df[df["y_bin"] == 0].sort_values("prob_bin_GRU_Uni_CausalCompact", ascending=False).head(6)
    print(fp_uni[cols_show].to_string(index=False))

    print("\n=== 6. LOSO HARDEST FALSE POSITIVES & MISSED GT (Offline Bi-GRU) ===")
    if "loso_prob_bin_GRU_OfflineCompact" in df.columns:
        loso_fn = df[df["y_bin"] == 1].sort_values("loso_prob_bin_GRU_OfflineCompact").head(6)
        loso_fp = df[df["y_bin"] == 0].sort_values("loso_prob_bin_GRU_OfflineCompact", ascending=False).head(6)
        print("-- LOSO Missed GT --")
        print(loso_fn[cols_show].to_string(index=False))
        print("-- LOSO False Positives --")
        print(loso_fp[cols_show].to_string(index=False))

    # Per-domain breakdown at K=126 and K=254 for key LOSO and In-Sample methods
    print("\n=== 7. BUDGET-MATCHED DOMAIN BREAKDOWN (K=126 & K=254) ===")
    score_candidates = [
        ("InSample", "XGB_CausalCompact", "prob_bin_XGB_CausalCompact"),
        ("InSample", "GRU_Uni_CausalCompact", "prob_bin_GRU_Uni_CausalCompact"),
        ("InSample", "LSTM_Uni_CausalCompact", "prob_bin_LSTM_Uni_CausalCompact"),
        ("InSample", "GRU_Bi_CausalCompact", "prob_bin_GRU_Bi_CausalCompact"),
        ("InSample", "GRU_Bi_OfflineCompact", "prob_bin_GRU_Bi_OfflineCompact"),
        ("InSample", "LSTM_Bi_OfflineCompact", "prob_bin_LSTM_Bi_OfflineCompact"),
        ("LOSO", "XGB_CausalCompact", "loso_prob_bin_XGB_CausalCompact"),
        ("LOSO", "GRU_Uni_CausalCompact", "loso_prob_bin_GRU_CausalCompact"),
        ("LOSO", "LSTM_Uni_CausalCompact", "loso_prob_bin_LSTM_CausalCompact"),
        ("LOSO", "GRU_Bi_CausalCompact", "loso_prob_bin_GRU_CausalCompact_BiDir"),
        ("LOSO", "XGB_OfflineCompact", "loso_prob_bin_XGB_OfflineCompact"),
        ("LOSO", "GRU_Bi_OfflineCompact", "loso_prob_bin_GRU_OfflineCompact"),
        ("LOSO", "LSTM_Bi_OfflineCompact", "loso_prob_bin_LSTM_OfflineCompact"),
    ]
    rows_b = []
    y_true = df["y_bin"].values
    roles = df["role_type"].values
    for ev, name, col in score_candidates:
        if col not in df.columns:
            continue
        sc = df[col].values
        for K in [126, 254]:
            top_idx = np.argsort(sc, kind="mergesort")[::-1][:K]
            pred = np.zeros(len(df), dtype=int)
            pred[top_idx] = 1
            tp = int(((pred == 1) & (y_true == 1)).sum())
            p = tp / K
            r = tp / 126
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            fin_r = int(((pred == 1) & (roles == "final")).sum()) / 70.0
            st_r = int(((pred == 1) & (roles == "state")).sum()) / 56.0
            rdict = {
                "Eval": ev, "Method": name, "K": K, "TP": tp,
                "P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4),
                "Final_R": round(fin_r, 4), "State_R": round(st_r, 4),
            }
            for dom in ["Slides", "LinAlg_Matrix", "Math", "Coding"]:
                dm = df["domain"].values == dom
                dtp = int(((pred == 1) & (y_true == 1) & dm).sum())
                dk = int(((pred == 1) & dm).sum())
                dgt = int(((y_true == 1) & dm).sum())
                dp = dtp / dk if dk else 0.0
                dr = dtp / dgt if dgt else 0.0
                df1 = 2 * dp * dr / (dp + dr) if (dp + dr) else 0.0
                rdict[f"{dom}_K"] = dk
                rdict[f"{dom}_TP"] = dtp
                rdict[f"{dom}_F1"] = round(df1, 4)
            rows_b.append(rdict)
    bdf = pd.DataFrame(rows_b)
    bdf.to_csv(OUT_DIR / "budget_domain_role_breakdown.csv", index=False)
    print(bdf.to_string(index=False))


if __name__ == "__main__":
    main()

