import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
PILOT_DIR = ROOT / "scratch" / "l2_supervised_pilot"
MODELS_ROOT = PILOT_DIR / "models"
RES_DIR = PILOT_DIR / "visual_results"


def main():
    summary_rows = []
    sess_rows = []
    curve_summary_rows = []

    arch_dirs = ["cnn", "vit", "vit_gru", "vit_lstm", "cnn_gru", "cnn_lstm"]
    for ad in arch_dirs:
        p = MODELS_ROOT / ad
        for variant in ["frozen", "partial_ft"]:
            tag = f"{ad}_{variant}"
            ev_path = p / f"{tag}_eval.json"
            assert ev_path.exists(), f"Missing {ev_path}"
            ev = json.loads(ev_path.read_text(encoding="utf-8"))
            ps = ev["pooled_loso_summary"]
            ps["UI_FullTrain_Acc"] = ev["ui_full_train_acc"]
            ps["UI_FullTrain_MF1"] = ev["ui_full_train_mf1"]
            ps["UI_Epochs"] = ev["ui_epochs"]
            summary_rows.append(ps)

            scsv = pd.read_csv(p / f"loso_{tag}_sessions.csv")
            sess_rows.append(scsv)

            ccsv = pd.read_csv(p / f"loso_{tag}_curves.csv")
            ep_agg = ccsv.groupby("epoch")[["train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1"]].mean().reset_index()
            ep_agg.insert(0, "Tag", tag)
            curve_summary_rows.append(ep_agg)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(RES_DIR / "all_12_visual_loso_summary.csv", index=False)

    df_sess = pd.concat(sess_rows, ignore_index=True)
    df_sess.to_csv(RES_DIR / "all_12_visual_per_session.csv", index=False)

    df_curves = pd.concat(curve_summary_rows, ignore_index=True)
    df_curves.to_csv(RES_DIR / "all_12_visual_mean_curves.csv", index=False)

    print("=== POOLED 3-CLASS LOSO COMPARISON (ALL 12 VARIANTS) ===")
    cols = [
        "Arch", "Variant", "Total_Params", "Trainable_Params", "Total_LOSO_Train_Sec",
        "Infer_Ms_Per_Frame", "Mean_Train_Acc", "Acc_3cls", "Macro_F1", "State_F1",
        "Final_F1", "Bg_F1", "Bg_FPR", "K126_TP", "K126_F1", "K254_TP", "K254_F1", "CM_3x3"
    ]
    print(df_sum[cols].to_string(index=False))

    print("\n=== DOMAIN PERFORMANCE AT BUDGET K=126 & K=254 ===")
    dom_cols = [
        "Arch", "Variant", "K126_TP", "K126_F1", "K126_Slides_F1", "K126_LinAlg_Matrix_F1",
        "K126_Math_F1", "K126_Coding_F1", "K254_TP", "K254_F1", "K254_Slides_F1",
        "K254_LinAlg_Matrix_F1", "K254_Math_F1", "K254_Coding_F1"
    ]
    print(df_sum[dom_cols].to_string(index=False))

    print("\n=== UNSEEN MATH & CODING SESSION PERFORMANCE (PER-SESSION) ===")
    mc = df_sess[df_sess["Domain"].isin(["Math", "Coding"])][
        ["Arch", "Variant", "Session", "Pred_K", "TP", "FP", "FN", "Bin_F1", "Macro_F1", "State_F1", "Final_F1", "ROC_AUC"]
    ]
    print(mc.to_string(index=False))

    # Also summarize existing tabular/sequence baselines for direct comparison
    b_3cls = pd.read_csv(PILOT_DIR / "loso_3cls_results.csv")
    b_bud = pd.read_csv(PILOT_DIR / "budget_matched_results.csv")
    print("\n=== EXISTING NON-END-TO-END FEATURE BASELINES (FROM PREVIOUS PILOT) ===")
    print(b_3cls[["Model", "Features", "Direction", "Acc_3cls", "Macro_F1", "State_F1", "Final_F1", "Bg_F1", "CM_3x3"]].to_string(index=False))
    b_bud_sub = b_bud[(b_bud["Eval"] == "LOSO") & (b_bud["Task"] == "3Class_KFScore")]
    print("\n=== EXISTING 3-CLASS BUDGET K=126 & K=254 ===")
    print(b_bud_sub[["Method", "Budget_K", "TP", "Precision", "Recall", "F1", "Final_Rec", "State_Rec"]].to_string(index=False))


if __name__ == "__main__":
    main()

