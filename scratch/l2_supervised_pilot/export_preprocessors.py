import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import sys
ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
PILOT_DIR = ROOT / "scratch" / "l2_supervised_pilot"
sys.path.insert(0, str(PILOT_DIR))

from run_pilot import SeqKeyframeRNN, build_group_batches, extract_rnn_predictions, DEVICE

def main():
    df = pd.read_csv(PILOT_DIR / "pilot_dataset.csv")
    vit_mat = np.load(PILOT_DIR / "pilot_vit.npy")
    meta = json.loads((PILOT_DIR / "feature_meta.json").read_text(encoding="utf-8"))
    ref_preds = pd.read_csv(PILOT_DIR / "frame_predictions.csv")

    causal_cols = meta["causal_features"]
    offline_cols = causal_cols + meta["offline_only_features"]

    preprocs = {}
    for cfg_name, feat_cols, use_vit in [
        ("CausalCompact", causal_cols, False),
        ("CausalPlusViT16", causal_cols, True),
        ("OfflineCompact", offline_cols, False),
        ("OfflinePlusViT16", offline_cols, True),
    ]:
        scaler = StandardScaler()
        X_tab = scaler.fit_transform(df[feat_cols].values.astype(np.float32)).astype(np.float32)
        entry = {
            "feat_cols": feat_cols,
            "use_vit_pca": use_vit,
            "scaler": scaler,
            "pca": None,
            "pca_scaler": None,
        }
        if use_vit:
            pca = PCA(n_components=16, random_state=42)
            V_tr = pca.fit_transform(vit_mat)
            pca_scaler = StandardScaler()
            V_sc = pca_scaler.fit_transform(V_tr).astype(np.float32)
            entry["pca"] = pca
            entry["pca_scaler"] = pca_scaler
            X = np.hstack([X_tab, V_sc]).astype(np.float32)
        else:
            X = X_tab
        preprocs[cfg_name] = entry

        # Parity check vs saved frame_predictions.csv
        xgb_ckpt = PILOT_DIR / "checkpoints" / f"XGB_{cfg_name}_bin.json"
        clf = xgb.XGBClassifier()
        clf.load_model(str(xgb_ckpt))
        p_xgb = clf.predict_proba(X)[:, 1]
        max_diff_xgb = float(np.max(np.abs(p_xgb - ref_preds[f"prob_bin_XGB_{cfg_name}"].values)))
        assert max_diff_xgb < 1e-5, f"XGB parity mismatch {cfg_name}: {max_diff_xgb}"

        # Parity check GRU
        tag_dir = "Bi" if cfg_name.startswith("Offline") else "Uni"
        gru_ckpt = torch.load(PILOT_DIR / "checkpoints" / f"GRU_{tag_dir}_{cfg_name}_bin.pt", map_location=DEVICE, weights_only=True)
        model = SeqKeyframeRNN(
            in_dim=gru_ckpt["in_dim"],
            hidden_dim=gru_ckpt["hidden_dim"],
            out_dim=gru_ckpt["out_dim"],
            rnn_type=gru_ckpt["rnn_type"],
            bidirectional=gru_ckpt["bidirectional"],
            dropout=0.0,
        ).to(DEVICE)
        model.load_state_dict(gru_ckpt["state_dict"])
        all_mask = np.ones(len(df), dtype=bool)
        batch = build_group_batches(df, X, df["y_bin"].values, df["y_3cls"].values, all_mask)
        p_gru, _ = extract_rnn_predictions(model, batch, "binary", len(df))
        max_diff_gru = float(np.max(np.abs(p_gru - ref_preds[f"prob_bin_GRU_{tag_dir}_{cfg_name}"].values)))
        assert max_diff_gru < 1e-4, f"GRU parity mismatch {cfg_name}: {max_diff_gru}"
        print(f"[PARITY OK] {cfg_name}: xgb_diff={max_diff_xgb:.2e}, gru_diff={max_diff_gru:.2e}")

    out_pkl = PILOT_DIR / "preprocessors.joblib"
    joblib.dump(preprocs, out_pkl)
    print(f"Saved preprocessors to {out_pkl}")


if __name__ == "__main__":
    main()

