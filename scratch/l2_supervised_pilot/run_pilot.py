import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import xgboost as xgb
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
OUT_DIR = ROOT / "scratch" / "l2_supervised_pilot"
CKPT_DIR = OUT_DIR / "checkpoints"
CURVE_DIR = OUT_DIR / "curves"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
CURVE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SESSIONS = [
    "slides_AA",
    "linear_algebra_session",
    "matrix-sesson",
    "MATH-SESSION",
    "math_test_frames",
    "CODING_SESSION",
    "coding_test_frames_l1_curated",
]
DOMAINS = ["Slides", "LinAlg_Matrix", "Math", "Coding"]


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SeqKeyframeRNN(nn.Module):
    """Compact sequence model supporting unidirectional (causal) and bidirectional GRU/LSTM."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 32,
        out_dim: int = 1,
        rnn_type: str = "GRU",
        bidirectional: bool = False,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.rnn_type = rnn_type
        self.bidirectional = bidirectional
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        rnn_cls = nn.GRU if rnn_type.upper() == "GRU" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        enc_dim = hidden_dim * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(enc_dim, out_dim),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        T_max = x.size(1)
        h = self.in_proj(x)
        packed = pack_padded_sequence(
            h, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out_packed, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(
            out_packed, batch_first=True, total_length=T_max
        )
        return self.head(out)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def prepare_features(
    df: pd.DataFrame,
    vit_mat: np.ndarray,
    feat_cols: List[str],
    train_mask: np.ndarray,
    use_vit_pca: bool = False,
    n_pca: int = 16,
) -> Tuple[np.ndarray, float]:
    scaler = StandardScaler()
    X_tab = np.zeros((len(df), len(feat_cols)), dtype=np.float32)
    X_raw = df[feat_cols].values.astype(np.float32)
    X_tab[train_mask] = scaler.fit_transform(X_raw[train_mask])
    if (~train_mask).any():
        X_tab[~train_mask] = scaler.transform(X_raw[~train_mask])

    var_exp = 0.0
    if use_vit_pca:
        pca = PCA(n_components=n_pca, random_state=SEED)
        V_tr = pca.fit_transform(vit_mat[train_mask])
        var_exp = float(np.sum(pca.explained_variance_ratio_))
        pca_scaler = StandardScaler()
        V_all = np.zeros((len(df), n_pca), dtype=np.float32)
        V_all[train_mask] = pca_scaler.fit_transform(V_tr)
        if (~train_mask).any():
            V_all[~train_mask] = pca_scaler.transform(pca.transform(vit_mat[~train_mask]))
        X = np.hstack([X_tab, V_all]).astype(np.float32)
    else:
        X = X_tab
    return X, var_exp


def build_group_batches(
    df: pd.DataFrame,
    X: np.ndarray,
    y_bin: np.ndarray,
    y_3cls: np.ndarray,
    subset_mask: np.ndarray,
):
    """Pack groups selected by subset_mask into padded sequence tensors."""
    sub_df = df.loc[subset_mask].copy()
    sub_df["_row_idx"] = np.where(subset_mask)[0]
    groups = []
    for (s, gid), gdf in sub_df.groupby(["session", "group_id"], sort=False):
        gdf = gdf.sort_values("pos_in_group")
        ridxs = gdf["_row_idx"].values
        groups.append(
            {
                "session": s,
                "group_id": int(gid),
                "row_indices": ridxs,
                "x": X[ridxs],
                "y_bin": y_bin[ridxs],
                "y_3cls": y_3cls[ridxs],
            }
        )
    max_len = max(len(g["row_indices"]) for g in groups)
    B = len(groups)
    D = X.shape[1]
    x_pad = np.zeros((B, max_len, D), dtype=np.float32)
    yb_pad = np.zeros((B, max_len), dtype=np.float32)
    y3_pad = np.zeros((B, max_len), dtype=np.int64)
    mask_pad = np.zeros((B, max_len), dtype=np.float32)
    lengths = np.zeros(B, dtype=np.int64)
    for b, g in enumerate(groups):
        L = len(g["row_indices"])
        lengths[b] = L
        x_pad[b, :L] = g["x"]
        yb_pad[b, :L] = g["y_bin"]
        y3_pad[b, :L] = g["y_3cls"]
        mask_pad[b, :L] = 1.0
    return {
        "groups": groups,
        "x": torch.tensor(x_pad, device=DEVICE),
        "yb": torch.tensor(yb_pad, device=DEVICE),
        "y3": torch.tensor(y3_pad, device=DEVICE),
        "mask": torch.tensor(mask_pad, device=DEVICE),
        "lengths": torch.tensor(lengths, dtype=torch.int64),
    }


def eval_binary_metrics(
    df: pd.DataFrame,
    scores: np.ndarray,
    preds: np.ndarray,
    eval_mask: np.ndarray | None = None,
) -> Dict:
    if eval_mask is None:
        eval_mask = np.ones(len(df), dtype=bool)
    sub = df.loc[eval_mask]
    y = sub["y_bin"].values
    s = scores[eval_mask]
    p = preds[eval_mask]
    roles = sub["role_type"].values

    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    acc = float(accuracy_score(y, p))
    prec = float(precision_score(y, p, zero_division=0))
    rec = float(recall_score(y, p, zero_division=0))
    f1 = float(f1_score(y, p, zero_division=0))
    roc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else 0.5
    pr = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else 0.0
    fin_tot = int((roles == "final").sum())
    st_tot = int((roles == "state").sum())
    fin_tp = int(((p == 1) & (roles == "final")).sum())
    st_tp = int(((p == 1) & (roles == "state")).sum())

    dom_metrics = {}
    for dom in DOMAINS:
        dm = sub["domain"].values == dom
        if dm.any():
            dy, dp = y[dm], p[dm]
            d_tp = int(((dp == 1) & (dy == 1)).sum())
            d_k = int((dp == 1).sum())
            d_prec = d_tp / d_k if d_k else 0.0
            d_rec = d_tp / int(dy.sum()) if dy.sum() else 0.0
            d_f1 = 2 * d_prec * d_rec / (d_prec + d_rec) if (d_prec + d_rec) else 0.0
            dom_metrics[f"{dom}_K"] = d_k
            dom_metrics[f"{dom}_TP"] = d_tp
            dom_metrics[f"{dom}_F1"] = round(d_f1, 4)

    # Group coverage diagnostics
    sub_eval = sub.copy()
    sub_eval["_pred"] = p
    grp_exact = 0
    grp_hit_any = 0
    grp_total = 0
    for (_, _), g in sub_eval.groupby(["session", "group_id"]):
        grp_total += 1
        if (g["_pred"].values == g["y_bin"].values).all():
            grp_exact += 1
        if ((g["_pred"].values == 1) & (g["y_bin"].values == 1)).any():
            grp_hit_any += 1

    return {
        "N": int(len(y)),
        "Pred_K": int((p == 1).sum()),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "ROC_AUC": round(roc, 4),
        "PR_AUC": round(pr, 4),
        "Final_Rec": round(fin_tp / fin_tot, 4) if fin_tot else 0.0,
        "State_Rec": round(st_tp / st_tot, 4) if st_tot else 0.0,
        "Grp_Exact": grp_exact,
        "Grp_HitAny": grp_hit_any,
        "Grp_Total": grp_total,
        **dom_metrics,
    }


def eval_3cls_metrics(df: pd.DataFrame, probs: np.ndarray, preds: np.ndarray) -> Dict:
    y3 = df["y_3cls"].values
    cm = confusion_matrix(y3, preds, labels=[0, 1, 2])
    acc = float(accuracy_score(y3, preds))
    p_per = precision_score(y3, preds, labels=[0, 1, 2], average=None, zero_division=0)
    r_per = recall_score(y3, preds, labels=[0, 1, 2], average=None, zero_division=0)
    f_per = f1_score(y3, preds, labels=[0, 1, 2], average=None, zero_division=0)
    macro_f1 = float(np.mean(f_per))
    # Binary projection from 3-class: score = P(state) + P(final), pred = (preds > 0)
    kf_score = probs[:, 1] + probs[:, 2]
    kf_pred = (preds > 0).astype(int)
    bin_proj = eval_binary_metrics(df, kf_score, kf_pred)
    return {
        "Acc_3cls": round(acc, 4),
        "Macro_F1": round(macro_f1, 4),
        "Bg_P": round(float(p_per[0]), 4),
        "Bg_R": round(float(r_per[0]), 4),
        "Bg_F1": round(float(f_per[0]), 4),
        "State_P": round(float(p_per[1]), 4),
        "State_R": round(float(r_per[1]), 4),
        "State_F1": round(float(f_per[1]), 4),
        "Final_P": round(float(p_per[2]), 4),
        "Final_R": round(float(r_per[2]), 4),
        "Final_F1": round(float(f_per[2]), 4),
        "Pred_State_K": int((preds == 1).sum()),
        "Pred_Final_K": int((preds == 2).sum()),
        "CM_3x3": cm.tolist(),
        "BinProj_F1": bin_proj["F1"],
        "BinProj_ROC": bin_proj["ROC_AUC"],
        "BinProj_PR": bin_proj["PR_AUC"],
    }


def eval_at_budget(df: pd.DataFrame, scores: np.ndarray, budget: int) -> Dict:
    top_idx = np.argsort(scores, kind="mergesort")[::-1][:budget]
    preds = np.zeros(len(df), dtype=int)
    preds[top_idx] = 1
    m = eval_binary_metrics(df, scores, preds)
    m["Budget_K"] = budget
    return m


def train_xgb_binary(X_tr, y_tr, X_ev, save_path: Path | None = None):
    n_pos = max(1, int((y_tr == 1).sum()))
    n_neg = int((y_tr == 0).sum())
    clf = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=1.0,
        scale_pos_weight=n_neg / n_pos,
        random_state=SEED,
        n_jobs=4,
        eval_metric="logloss",
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr)], verbose=False)
    if save_path is not None:
        clf.save_model(str(save_path))
    probs = clf.predict_proba(X_ev)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return clf, probs, preds


def train_xgb_3cls(X_tr, y_tr, X_ev, save_path: Path | None = None):
    sw = compute_sample_weight("balanced", y_tr)
    clf = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=1.0,
        objective="multi:softprob",
        num_class=3,
        random_state=SEED,
        n_jobs=4,
        eval_metric="mlogloss",
    )
    clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_tr, y_tr)], verbose=False)
    if save_path is not None:
        clf.save_model(str(save_path))
    probs = clf.predict_proba(X_ev)
    preds = np.argmax(probs, axis=1)
    return clf, probs, preds


def extract_rnn_predictions(model, batch, task: str, total_rows: int) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        logits = model(batch["x"], batch["lengths"])
        if task == "binary":
            probs_t = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
            out_scores = np.zeros(total_rows, dtype=np.float32)
            for b, g in enumerate(batch["groups"]):
                L = len(g["row_indices"])
                out_scores[g["row_indices"]] = probs_t[b, :L]
            out_preds = (out_scores >= 0.5).astype(int)
            return out_scores, out_preds
        else:
            probs_t = torch.softmax(logits, dim=-1).cpu().numpy()
            out_probs = np.zeros((total_rows, 3), dtype=np.float32)
            for b, g in enumerate(batch["groups"]):
                L = len(g["row_indices"])
                out_probs[g["row_indices"]] = probs_t[b, :L]
            out_preds = np.argmax(out_probs, axis=1)
            return out_probs, out_preds


def train_rnn(
    df: pd.DataFrame,
    X: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    rnn_type: str,
    bidirectional: bool,
    task: str = "binary",
    epochs: int = 250,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.15,
    hidden_dim: int = 32,
    save_path: Path | None = None,
    curve_path: Path | None = None,
):
    set_seed(SEED)
    y_bin = df["y_bin"].values
    y_3cls = df["y_3cls"].values
    tr_batch = build_group_batches(df, X, y_bin, y_3cls, train_mask)
    ev_batch = build_group_batches(df, X, y_bin, y_3cls, eval_mask)

    out_dim = 1 if task == "binary" else 3
    model = SeqKeyframeRNN(
        in_dim=X.shape[1],
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        rnn_type=rnn_type,
        bidirectional=bidirectional,
        dropout=dropout,
    ).to(DEVICE)

    mask_bool = tr_batch["mask"] > 0.5
    if task == "binary":
        y_tr_valid = tr_batch["yb"][mask_bool]
        n_pos = max(1.0, float((y_tr_valid > 0.5).sum().item()))
        n_neg = float((y_tr_valid <= 0.5).sum().item())
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([n_neg / n_pos], device=DEVICE)
        )
    else:
        y_tr_valid = tr_batch["y3"][mask_bool]
        counts = torch.bincount(y_tr_valid, minlength=3).float().clamp(min=1.0)
        weights = counts.sum() / (3.0 * counts)
        criterion = nn.CrossEntropyLoss(weight=weights.to(DEVICE))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-4
    )

    curve_rows = []
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(tr_batch["x"], tr_batch["lengths"])
        if task == "binary":
            loss = criterion(logits.squeeze(-1)[mask_bool], tr_batch["yb"][mask_bool])
        else:
            loss = criterion(logits[mask_bool], tr_batch["y3"][mask_bool])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if curve_path is not None and (ep == 1 or ep % 25 == 0 or ep == epochs):
            with torch.no_grad():
                tr_scores, tr_preds = extract_rnn_predictions(model, tr_batch, task, len(df))
                if task == "binary":
                    m = eval_binary_metrics(df, tr_scores, tr_preds, train_mask)
                    curve_rows.append(
                        {
                            "epoch": ep,
                            "loss": round(float(loss.item()), 5),
                            "acc": m["Accuracy"],
                            "prec": m["Precision"],
                            "rec": m["Recall"],
                            "f1": m["F1"],
                            "final_rec": m["Final_Rec"],
                            "state_rec": m["State_Rec"],
                            "pred_k": m["Pred_K"],
                        }
                    )
                else:
                    sub_tr = df.loc[train_mask]
                    m = eval_3cls_metrics(sub_tr, tr_scores[train_mask], tr_preds[train_mask])
                    curve_rows.append(
                        {
                            "epoch": ep,
                            "loss": round(float(loss.item()), 5),
                            "acc_3cls": m["Acc_3cls"],
                            "macro_f1": m["Macro_F1"],
                            "state_r": m["State_R"],
                            "final_r": m["Final_R"],
                            "state_f1": m["State_F1"],
                            "final_f1": m["Final_F1"],
                        }
                    )

    if curve_path is not None and curve_rows:
        pd.DataFrame(curve_rows).to_csv(curve_path, index=False)
    if save_path is not None:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "in_dim": X.shape[1],
                "hidden_dim": hidden_dim,
                "out_dim": out_dim,
                "rnn_type": rnn_type,
                "bidirectional": bidirectional,
                "params": count_params(model),
            },
            save_path,
        )

    ev_scores, ev_preds = extract_rnn_predictions(model, ev_batch, task, len(df))
    return model, count_params(model), curve_rows, ev_scores, ev_preds


def main():
    t0 = time.time()
    print(f"Running pilot on device={DEVICE}")
    df = pd.read_csv(OUT_DIR / "pilot_dataset.csv")
    vit_mat = np.load(OUT_DIR / "pilot_vit.npy")
    meta = json.loads((OUT_DIR / "feature_meta.json").read_text(encoding="utf-8"))
    causal_cols = meta["causal_features"]
    offline_cols = causal_cols + meta["offline_only_features"]

    all_mask = np.ones(len(df), dtype=bool)
    y_bin = df["y_bin"].values
    y_3cls = df["y_3cls"].values

    # Feature configurations to test systematically
    feature_configs = [
        ("CausalCompact", causal_cols, False),
        ("CausalPlusViT16", causal_cols, True),
        ("OfflineCompact", offline_cols, False),
        ("OfflinePlusViT16", offline_cols, True),
    ]

    insample_bin_rows = []
    insample_3cls_rows = []
    budget_rows = []
    session_breakdown_rows = []
    pred_store = df[["uid", "session", "domain", "group_id", "filename", "pos_in_group", "group_len", "timestamp_str", "role_type", "y_bin", "y_3cls", "num_tokens", "prev_d_ssim", "next_dt_sec"]].copy()

    pca_variance_info = {}

    print("\n=== PRIMARY EXPERIMENT: IN-SAMPLE LEARNING CAPACITY (ALL 7 SESSIONS, N=1264) ===")
    for cfg_name, feat_cols, use_vit in feature_configs:
        X_all, var_exp = prepare_features(df, vit_mat, feat_cols, all_mask, use_vit_pca=use_vit, n_pca=16)
        if use_vit:
            pca_variance_info[cfg_name] = round(var_exp, 4)

        # 1) XGBoost
        xgb_bin_tag = f"XGB_{cfg_name}"
        clf_b, p_xgb_b, pred_xgb_b = train_xgb_binary(
            X_all, y_bin, X_all, CKPT_DIR / f"{xgb_bin_tag}_bin.json"
        )
        m_xgb_b = eval_binary_metrics(df, p_xgb_b, pred_xgb_b)
        insample_bin_rows.append({"Model": "XGBoost", "Features": cfg_name, "Direction": "Frame", "Params": f"{clf_b.n_estimators} trees (d=3)", "Dim": X_all.shape[1], **m_xgb_b})
        for K in [126, 254]:
            bm = eval_at_budget(df, p_xgb_b, K)
            budget_rows.append({"Eval": "InSample", "Task": "Binary", "Method": f"XGB_{cfg_name}", **bm})
        pred_store[f"prob_bin_XGB_{cfg_name}"] = p_xgb_b
        pred_store[f"pred_bin_XGB_{cfg_name}"] = pred_xgb_b

        _, p_xgb_3, pred_xgb_3 = train_xgb_3cls(
            X_all, y_3cls, X_all, CKPT_DIR / f"{xgb_bin_tag}_3cls.json"
        )
        m_xgb_3 = eval_3cls_metrics(df, p_xgb_3, pred_xgb_3)
        insample_3cls_rows.append({"Model": "XGBoost", "Features": cfg_name, "Direction": "Frame", "Params": f"{clf_b.n_estimators} trees x3", "Dim": X_all.shape[1], **m_xgb_3})
        for K in [126, 254]:
            bm = eval_at_budget(df, p_xgb_3[:, 1] + p_xgb_3[:, 2], K)
            budget_rows.append({"Eval": "InSample", "Task": "3Class_KFScore", "Method": f"XGB_{cfg_name}", **bm})
        pred_store[f"pred_3cls_XGB_{cfg_name}"] = pred_xgb_3

        # 2 & 3) GRU and LSTM (Unidirectional on Causal; Bidirectional on Offline AND Causal->BiRNN ablation)
        directions = [False, True] if cfg_name == "CausalCompact" else ([False] if cfg_name.startswith("Causal") else [True])
        for rnn_type in ["GRU", "LSTM"]:
            for bidir in directions:
                dir_label = "BiDir(OfflineSeq)" if bidir else "UniDir(Causal)"
                tag = f"{rnn_type}_{'Bi' if bidir else 'Uni'}_{cfg_name}"

                # Task A: Binary
                _, n_par_b, c_b, p_rnn_b, pred_rnn_b = train_rnn(
                    df, X_all, all_mask, all_mask,
                    rnn_type=rnn_type, bidirectional=bidir, task="binary", epochs=250,
                    save_path=CKPT_DIR / f"{tag}_bin.pt",
                    curve_path=CURVE_DIR / f"{tag}_bin_curve.csv",
                )
                m_rnn_b = eval_binary_metrics(df, p_rnn_b, pred_rnn_b)
                insample_bin_rows.append({"Model": rnn_type, "Features": cfg_name, "Direction": dir_label, "Params": n_par_b, "Dim": X_all.shape[1], "Final_Loss": c_b[-1]["loss"], **m_rnn_b})
                for K in [126, 254]:
                    bm = eval_at_budget(df, p_rnn_b, K)
                    budget_rows.append({"Eval": "InSample", "Task": "Binary", "Method": tag, **bm})
                pred_store[f"prob_bin_{tag}"] = p_rnn_b
                pred_store[f"pred_bin_{tag}"] = pred_rnn_b

                # Per-session breakdown for key models
                if cfg_name in ("CausalCompact", "OfflineCompact"):
                    for s in SESSIONS:
                        sm = (df["session"].values == s)
                        sm_m = eval_binary_metrics(df, p_rnn_b, pred_rnn_b, sm)
                        session_breakdown_rows.append({"Eval": "InSample", "Method": tag, "Session": s, "Domain": df.loc[sm, "domain"].iloc[0], "GT_K": int(df.loc[sm, "y_bin"].sum()), **sm_m})

                # Task B: 3-Class
                _, n_par_3, c_3, p_rnn_3, pred_rnn_3 = train_rnn(
                    df, X_all, all_mask, all_mask,
                    rnn_type=rnn_type, bidirectional=bidir, task="3cls", epochs=250,
                    save_path=CKPT_DIR / f"{tag}_3cls.pt",
                    curve_path=CURVE_DIR / f"{tag}_3cls_curve.csv",
                )
                m_rnn_3 = eval_3cls_metrics(df, p_rnn_3, pred_rnn_3)
                insample_3cls_rows.append({"Model": rnn_type, "Features": cfg_name, "Direction": dir_label, "Params": n_par_3, "Dim": X_all.shape[1], "Final_Loss": c_3[-1]["loss"], **m_rnn_3})
                for K in [126, 254]:
                    bm = eval_at_budget(df, p_rnn_3[:, 1] + p_rnn_3[:, 2], K)
                    budget_rows.append({"Eval": "InSample", "Task": "3Class_KFScore", "Method": tag, **bm})
                pred_store[f"pred_3cls_{tag}"] = pred_rnn_3
                pred_store[f"prob_state_{tag}"] = p_rnn_3[:, 1]
                pred_store[f"prob_final_{tag}"] = p_rnn_3[:, 2]

        # Session breakdown for XGBoost on key feature sets too
        if cfg_name in ("CausalCompact", "OfflineCompact"):
            p_x = pred_store[f"prob_bin_XGB_{cfg_name}"].values
            pr_x = pred_store[f"pred_bin_XGB_{cfg_name}"].values
            for s in SESSIONS:
                sm = (df["session"].values == s)
                sm_m = eval_binary_metrics(df, p_x, pr_x, sm)
                session_breakdown_rows.append({"Eval": "InSample", "Method": f"XGB_{cfg_name}", "Session": s, "Domain": df.loc[sm, "domain"].iloc[0], "GT_K": int(df.loc[sm, "y_bin"].sum()), **sm_m})

    df_in_bin = pd.DataFrame(insample_bin_rows)
    df_in_3cls = pd.DataFrame(insample_3cls_rows)
    print(df_in_bin[["Model", "Features", "Direction", "Params", "Pred_K", "TP", "FP", "FN", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "Final_Rec", "State_Rec"]].to_string(index=False))
    print("\n--- IN-SAMPLE 3-CLASS ---")
    print(df_in_3cls[["Model", "Features", "Direction", "Acc_3cls", "Macro_F1", "Bg_F1", "State_R", "State_F1", "Final_R", "Final_F1", "BinProj_F1"]].to_string(index=False))

    print("\n=== SECONDARY EXPERIMENT: LEAVE-ONE-SESSION-OUT (LOSO, 7 FOLDS) ===")
    loso_configs = [
        ("CausalCompact", causal_cols, False, False),
        ("CausalPlusViT16", causal_cols, True, False),
        ("CausalCompact_BiDir", causal_cols, False, True),
        ("OfflineCompact", offline_cols, False, True),
        ("OfflinePlusViT16", offline_cols, True, True),
    ]
    loso_bin_rows = []
    loso_3cls_rows = []

    for cfg_name, feat_cols, use_vit, bidir_rnn in loso_configs:
        run_xgb = (cfg_name != "CausalCompact_BiDir")
        oof_xgb_b = np.zeros(len(df), dtype=np.float32)
        oof_xgb_3 = np.zeros((len(df), 3), dtype=np.float32)
        oof_rnn_b = {m: np.zeros(len(df), dtype=np.float32) for m in ["GRU", "LSTM"]}
        oof_rnn_3 = {m: np.zeros((len(df), 3), dtype=np.float32) for m in ["GRU", "LSTM"]}

        for hold_s in SESSIONS:
            tr_mask = (df["session"].values != hold_s)
            te_mask = (df["session"].values == hold_s)
            X_fold, _ = prepare_features(df, vit_mat, feat_cols, tr_mask, use_vit_pca=use_vit, n_pca=16)

            if run_xgb:
                _, p_xb, _ = train_xgb_binary(X_fold[tr_mask], y_bin[tr_mask], X_fold[te_mask])
                oof_xgb_b[te_mask] = p_xb
                _, p_x3, _ = train_xgb_3cls(X_fold[tr_mask], y_3cls[tr_mask], X_fold[te_mask])
                oof_xgb_3[te_mask] = p_x3

            for rnn_type in ["GRU", "LSTM"]:
                _, _, _, p_rb, _ = train_rnn(
                    df, X_fold, tr_mask, te_mask,
                    rnn_type=rnn_type, bidirectional=bidir_rnn, task="binary",
                    epochs=120, lr=3e-3, weight_decay=5e-4, dropout=0.20,
                )
                oof_rnn_b[rnn_type][te_mask] = p_rb[te_mask]

                _, _, _, p_r3, _ = train_rnn(
                    df, X_fold, tr_mask, te_mask,
                    rnn_type=rnn_type, bidirectional=bidir_rnn, task="3cls",
                    epochs=120, lr=3e-3, weight_decay=5e-4, dropout=0.20,
                )
                oof_rnn_3[rnn_type][te_mask] = p_r3[te_mask]

        if run_xgb:
            pr_xb = (oof_xgb_b >= 0.5).astype(int)
            m_xb = eval_binary_metrics(df, oof_xgb_b, pr_xb)
            loso_bin_rows.append({"Model": "XGBoost", "Features": cfg_name, "Direction": "Frame", **m_xb})
            pred_store[f"loso_prob_bin_XGB_{cfg_name}"] = oof_xgb_b
            for K in [126, 254]:
                bm = eval_at_budget(df, oof_xgb_b, K)
                budget_rows.append({"Eval": "LOSO", "Task": "Binary", "Method": f"LOSO_XGB_{cfg_name}", **bm})

            pr_x3 = np.argmax(oof_xgb_3, axis=1)
            m_x3 = eval_3cls_metrics(df, oof_xgb_3, pr_x3)
            loso_3cls_rows.append({"Model": "XGBoost", "Features": cfg_name, "Direction": "Frame", **m_x3})
            if cfg_name in ("CausalCompact", "OfflineCompact"):
                for s in SESSIONS:
                    sm = (df["session"].values == s)
                    sm_m = eval_binary_metrics(df, oof_xgb_b, pr_xb, sm)
                    session_breakdown_rows.append({"Eval": "LOSO", "Method": f"LOSO_XGB_{cfg_name}", "Session": s, "Domain": df.loc[sm, "domain"].iloc[0], "GT_K": int(df.loc[sm, "y_bin"].sum()), **sm_m})

        for rnn_type in ["GRU", "LSTM"]:
            dir_lbl = "BiDir(OfflineSeq)" if bidir_rnn else "UniDir(Causal)"
            tag = f"LOSO_{rnn_type}_{'Bi' if bidir_rnn else 'Uni'}_{cfg_name}"
            pr_rb = (oof_rnn_b[rnn_type] >= 0.5).astype(int)
            m_rb = eval_binary_metrics(df, oof_rnn_b[rnn_type], pr_rb)
            loso_bin_rows.append({"Model": rnn_type, "Features": cfg_name, "Direction": dir_lbl, **m_rb})
            pred_store[f"loso_prob_bin_{rnn_type}_{cfg_name}"] = oof_rnn_b[rnn_type]
            for K in [126, 254]:
                bm = eval_at_budget(df, oof_rnn_b[rnn_type], K)
                budget_rows.append({"Eval": "LOSO", "Task": "Binary", "Method": tag, **bm})

            pr_r3 = np.argmax(oof_rnn_3[rnn_type], axis=1)
            m_r3 = eval_3cls_metrics(df, oof_rnn_3[rnn_type], pr_r3)
            loso_3cls_rows.append({"Model": rnn_type, "Features": cfg_name, "Direction": dir_lbl, **m_r3})
            for K in [126, 254]:
                bm = eval_at_budget(df, oof_rnn_3[rnn_type][:, 1] + oof_rnn_3[rnn_type][:, 2], K)
                budget_rows.append({"Eval": "LOSO", "Task": "3Class_KFScore", "Method": tag, **bm})

            if cfg_name in ("CausalCompact", "CausalCompact_BiDir", "OfflineCompact"):
                for s in SESSIONS:
                    sm = (df["session"].values == s)
                    sm_m = eval_binary_metrics(df, oof_rnn_b[rnn_type], pr_rb, sm)
                    session_breakdown_rows.append({"Eval": "LOSO", "Method": tag, "Session": s, "Domain": df.loc[sm, "domain"].iloc[0], "GT_K": int(df.loc[sm, "y_bin"].sum()), **sm_m})

    df_loso_bin = pd.DataFrame(loso_bin_rows)
    df_loso_3cls = pd.DataFrame(loso_3cls_rows)
    df_budget = pd.DataFrame(budget_rows)
    df_sess = pd.DataFrame(session_breakdown_rows)

    print(df_loso_bin[["Model", "Features", "Direction", "Pred_K", "TP", "FP", "FN", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "Final_Rec", "State_Rec"]].to_string(index=False))
    print("\n--- LOSO BUDGET K=126 & K=254 (BINARY) ---")
    print(df_budget[(df_budget["Eval"] == "LOSO") & (df_budget["Task"] == "Binary")][["Method", "Budget_K", "TP", "FP", "FN", "Precision", "Recall", "F1", "Final_Rec", "State_Rec"]].to_string(index=False))

    # Save all tabular results and predictions
    df_in_bin.to_csv(OUT_DIR / "insample_binary_results.csv", index=False)
    df_in_3cls.to_csv(OUT_DIR / "insample_3cls_results.csv", index=False)
    df_loso_bin.to_csv(OUT_DIR / "loso_binary_results.csv", index=False)
    df_loso_3cls.to_csv(OUT_DIR / "loso_3cls_results.csv", index=False)
    df_budget.to_csv(OUT_DIR / "budget_matched_results.csv", index=False)
    df_sess.to_csv(OUT_DIR / "per_session_results.csv", index=False)
    pred_store.to_csv(OUT_DIR / "frame_predictions.csv", index=False)

    # Top XGBoost feature importances (Causal & Offline) for interpretability ("What they appear to be learning")
    X_c, _ = prepare_features(df, vit_mat, causal_cols, all_mask, use_vit_pca=False)
    clf_c, _, _ = train_xgb_binary(X_c, y_bin, X_c)
    imp_c = sorted(zip(causal_cols, clf_c.feature_importances_.tolist()), key=lambda x: x[1], reverse=True)[:15]
    X_o, _ = prepare_features(df, vit_mat, offline_cols, all_mask, use_vit_pca=False)
    clf_o, _, _ = train_xgb_binary(X_o, y_bin, X_o)
    imp_o = sorted(zip(offline_cols, clf_o.feature_importances_.tolist()), key=lambda x: x[1], reverse=True)[:15]

    run_summary = {
        "device": str(DEVICE),
        "runtime_sec": round(time.time() - t0, 2),
        "pca_variance_explained_full": pca_variance_info,
        "top15_xgb_causal_importance": [(k, round(v, 4)) for k, v in imp_c],
        "top15_xgb_offline_importance": [(k, round(v, 4)) for k, v in imp_o],
    }
    (OUT_DIR / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(f"\nCompleted full pilot in {run_summary['runtime_sec']}s! PCA16 var={pca_variance_info}")


if __name__ == "__main__":
    main()

