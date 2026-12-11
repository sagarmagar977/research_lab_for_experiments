"""
Phase 3 Offline Model Training, Sequence Neural Comparison, & End-to-End Evaluation.

Covers:
  1. Classical/ensemble models: ExtraTrees, XGBoost, LightGBM, RandomForest, DecisionTree, LogisticRegression
  2. Sequential neural models (PyTorch CUDA/CPU): GRU, BiGRU, LSTM, BiLSTM
  3. Combined (7-fold StratifiedGroupKFold) vs Domain-Specific (7-fold LOSO per domain)
  4. Standalone L2, Oracle L3, and End-to-End (L1 -> L2 -> L3) evaluation
  5. Saves best L2 & L3 production models to `L2_models/` and `L3_models/`
  6. Exports metric tables (`reports/`) and evaluation plots (`reports/plots/`).
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.features.frame_cache import build_or_load_session_frame_cache
from modules.features.l2_extractor import L2_ALL_FEATURES
from modules.features.l3_extractor import L3_ALL_FEATURES, L3FeatureExtractor
from modules.sequence_models import SequenceClassifier, SequenceModelWrapper


def _set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _best_f2_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_score = 0.5, -1.0
    for th in np.linspace(0.05, 0.85, 33):
        score = fbeta_score(y_true, (y_prob >= th).astype(int), beta=2.0, zero_division=0)
        if score > best_score:
            best_score = score
            best_th = float(th)
    return best_th


def _tune_threshold_inner_cv(base_clf, X_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray) -> float:
    """Tune F2 threshold on inner group-OOF predictions to avoid in-sample tree overfitting."""
    n_groups = len(np.unique(groups_tr))
    n_splits = min(3, n_groups)
    if n_splits < 2:
        return 0.5
    inner_cv = GroupKFold(n_splits=n_splits)
    inner_oof = np.zeros(len(y_tr), dtype=np.float32)
    for i_tr, i_va in inner_cv.split(X_tr, y_tr, groups_tr):
        m = clone(base_clf)
        m.fit(X_tr[i_tr], y_tr[i_tr])
        inner_oof[i_va] = m.predict_proba(X_tr[i_va])[:, 1]
    return _best_f2_threshold(y_tr, inner_oof)


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / max(1, tn + fp))
    return {
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(spec, 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def _make_classical_models(pos_weight: float) -> Dict[str, object]:
    return {
        "ExtraTrees": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(n_estimators=350, random_state=42, class_weight="balanced", n_jobs=-1)),
        ]),
        "XGBoost": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=250, max_depth=5, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85,
                scale_pos_weight=pos_weight, eval_metric="logloss",
                random_state=42, n_jobs=4,
            )),
        ]),
        "LightGBM": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", LGBMClassifier(
                n_estimators=250, learning_rate=0.05, num_leaves=31,
                class_weight="balanced", random_state=42, verbose=-1, n_jobs=4,
            )),
        ]),
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1)),
        ]),
        "DecisionTree": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42)),
        ]),
        "LogisticRegression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
    }


# SequenceClassifier is imported from modules.sequence_models


def _train_eval_seq_fold(
    df: pd.DataFrame,
    feat_cols: List[str],
    target_col: str,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    rnn_type: str,
    bidirectional: bool,
    epochs: int = 45,
) -> Tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_tr = scaler.fit_transform(imp.fit_transform(df.iloc[tr_idx][feat_cols].values.astype(np.float32)))
    X_va = scaler.transform(imp.transform(df.iloc[va_idx][feat_cols].values.astype(np.float32)))

    df_tr = df.iloc[tr_idx].copy()
    df_va = df.iloc[va_idx].copy()

    tr_seqs = []
    for _, grp in df_tr.groupby("session_id", sort=False):
        pos = np.searchsorted(tr_idx, grp.index.values)
        x_seq = torch.tensor(X_tr[pos], dtype=torch.float32, device=device).unsqueeze(0)
        y_seq = torch.tensor(grp[target_col].values.astype(np.float32), dtype=torch.float32, device=device).unsqueeze(0)
        tr_seqs.append((x_seq, y_seq))

    y_tr_all = df_tr[target_col].values
    pos_cnt = max(1, int(y_tr_all.sum()))
    neg_cnt = max(1, int(len(y_tr_all) - pos_cnt))
    pos_weight = torch.tensor([neg_cnt / pos_cnt], dtype=torch.float32, device=device)

    model = SequenceClassifier(len(feat_cols), hidden_dim=64, rnn_type=rnn_type, bidirectional=bidirectional).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.train()
    for _ in range(epochs):
        for x_seq, y_seq in tr_seqs:
            opt.zero_grad()
            logits = model(x_seq)
            loss = loss_fn(logits, y_seq)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        tr_probs = np.zeros(len(tr_idx), dtype=np.float32)
        for _, grp in df_tr.groupby("session_id", sort=False):
            pos = np.searchsorted(tr_idx, grp.index.values)
            x_seq = torch.tensor(X_tr[pos], dtype=torch.float32, device=device).unsqueeze(0)
            tr_probs[pos] = torch.sigmoid(model(x_seq)).squeeze(0).cpu().numpy()

        va_probs = np.zeros(len(va_idx), dtype=np.float32)
        for _, grp in df_va.groupby("session_id", sort=False):
            pos = np.searchsorted(va_idx, grp.index.values)
            x_seq = torch.tensor(X_va[pos], dtype=torch.float32, device=device).unsqueeze(0)
            va_probs[pos] = torch.sigmoid(model(x_seq)).squeeze(0).cpu().numpy()

    return tr_probs, va_probs


def run_benchmark(
    df: pd.DataFrame,
    feat_cols: List[str],
    target_col: str,
    level_name: str,
    scope_name: str,
    use_loso: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    _set_seed(42)
    y = df[target_col].values.astype(int)
    groups = df["session_id"].values
    if use_loso:
        cv = LeaveOneGroupOut()
        folds = list(cv.split(df, y, groups))
    else:
        cv = StratifiedGroupKFold(n_splits=7)
        folds = list(cv.split(df, df["domain_type"].astype(str).values, groups))

    X = df[feat_cols].values.astype(np.float32)
    pos_weight = max(1, int(len(y) - y.sum())) / max(1, int(y.sum()))

    results = []
    oof_probs_map: Dict[str, np.ndarray] = {}
    oof_preds_map: Dict[str, np.ndarray] = {}

    for mname, base_clf in _make_classical_models(pos_weight).items():
        oof_prob = np.zeros(len(df), dtype=np.float32)
        oof_pred = np.zeros(len(df), dtype=int)
        for tr_idx, va_idx in folds:
            th = _tune_threshold_inner_cv(base_clf, X[tr_idx], y[tr_idx], groups[tr_idx])
            clf = clone(base_clf)
            clf.fit(X[tr_idx], y[tr_idx])
            va_prob = clf.predict_proba(X[va_idx])[:, 1]
            oof_prob[va_idx] = va_prob
            oof_pred[va_idx] = (va_prob >= th).astype(int)

        metrics = _compute_metrics(y, oof_prob, oof_pred)
        results.append({"level": level_name, "scope": scope_name, "model": mname, **metrics})
        oof_probs_map[mname] = oof_prob
        oof_preds_map[mname] = oof_pred

    seq_configs = [
        ("GRU", "GRU", False),
        ("BiGRU", "GRU", True),
        ("LSTM", "LSTM", False),
        ("BiLSTM", "LSTM", True),
    ]
    for mname, rnn_type, bidir in seq_configs:
        oof_prob = np.zeros(len(df), dtype=np.float32)
        oof_pred = np.zeros(len(df), dtype=int)
        for tr_idx, va_idx in folds:
            tr_p, va_p = _train_eval_seq_fold(df, feat_cols, target_col, tr_idx, va_idx, rnn_type, bidir)
            th = _best_f2_threshold(y[tr_idx], tr_p)
            oof_prob[va_idx] = va_p
            oof_pred[va_idx] = (va_p >= th).astype(int)

        metrics = _compute_metrics(y, oof_prob, oof_pred)
        results.append({"level": level_name, "scope": scope_name, "model": mname, **metrics})
        oof_probs_map[mname] = oof_prob
        oof_preds_map[mname] = oof_pred

    return pd.DataFrame(results).sort_values("f2", ascending=False), oof_probs_map, oof_preds_map


def evaluate_end_to_end(
    df_l2: pd.DataFrame,
    df_l3: pd.DataFrame,
    l2_oof_preds: np.ndarray,
    best_l3_clf_factory,
) -> Dict[str, float]:
    """
    End-to-End L1 -> L2(OOF) -> L3(OOF) evaluation against true `final_frame` ground truth
    across all L1 candidate frames.
    """
    cv = StratifiedGroupKFold(n_splits=7)
    folds = list(cv.split(df_l2, df_l2["domain_type"].astype(str).values, df_l2["session_id"].values))

    # Build GT final set per session from df_l3
    gt_finals_by_sess: Dict[str, set] = {}
    for sid, grp in df_l3.groupby("session_id"):
        gt_finals_by_sess[sid] = set(grp[grp["final_frame"] == 1]["frame_filename"].tolist())

    # Cache bundles for L3 feature extraction on predicted L2 states
    sessions_root = ROOT / "sessions"
    cache_map = {}
    for sid in df_l2["session_id"].unique():
        cache_map[sid] = build_or_load_session_frame_cache(str(sessions_root / sid), session_id=sid)

    all_y_true = []
    all_y_pred = []
    all_y_prob = []

    for tr_idx, va_idx in folds:
        tr_sessions = set(df_l2.iloc[tr_idx]["session_id"].unique())
        va_sessions = set(df_l2.iloc[va_idx]["session_id"].unique())

        # Train L3 on GT L2 states from training sessions only
        l3_tr = df_l3[df_l3["session_id"].isin(tr_sessions)]
        X_tr = l3_tr[L3_ALL_FEATURES].values.astype(np.float32)
        y_tr = l3_tr["final_frame"].values.astype(int)
        g_tr = l3_tr["session_id"].values
        th_l3 = _tune_threshold_inner_cv(best_l3_clf_factory, X_tr, y_tr, g_tr)
        clf_l3 = clone(best_l3_clf_factory)
        clf_l3.fit(X_tr, y_tr)

        # Score predicted L2 states on validation sessions
        df_va = df_l2.iloc[va_idx].copy()
        df_va["l2_pred"] = l2_oof_preds[va_idx]

        for sid in va_sessions:
            sub = df_va[df_va["session_id"] == sid]
            pred_state_fns = sub[sub["l2_pred"] == 1]["frame_filename"].tolist()
            domain = str(sub["domain_type"].iloc[0])
            gt_finals = gt_finals_by_sess.get(sid, set())

            pred_prob_by_fn = {}
            if pred_state_fns:
                df_l3_va = L3FeatureExtractor.extract_session(cache_map[sid], pred_state_fns, domain_type=domain)
                if not df_l3_va.empty:
                    probs = clf_l3.predict_proba(df_l3_va[L3_ALL_FEATURES].values.astype(np.float32))[:, 1]
                    for fn, p in zip(df_l3_va["frame_filename"].tolist(), probs):
                        pred_prob_by_fn[fn] = float(p)

            for fn in sub["frame_filename"].tolist():
                p = pred_prob_by_fn.get(fn, 0.0)
                all_y_true.append(1 if fn in gt_finals else 0)
                all_y_prob.append(p)
                all_y_pred.append(1 if p >= th_l3 else 0)

    metrics = _compute_metrics(np.array(all_y_true), np.array(all_y_prob), np.array(all_y_pred))
    metrics["raw_l1_candidates"] = len(df_l2)
    metrics["l2_predicted_states"] = int(l2_oof_preds.sum())
    metrics["l3_predicted_finals"] = int(sum(all_y_pred))
    metrics["gt_finals"] = int(sum(all_y_true))
    return metrics


def _save_plots(df_res: pd.DataFrame, y_true: np.ndarray, oof_probs: Dict[str, np.ndarray], oof_preds: Dict[str, np.ndarray], level: str, plots_dir: Path):
    top_model = df_res.iloc[0]["model"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Model F2 / F1 / PR-AUC bar comparison
    top_df = df_res.head(8)
    x = np.arange(len(top_df))
    w = 0.25
    axes[0].bar(x - w, top_df["f2"], w, label="F2")
    axes[0].bar(x, top_df["f1"], w, label="F1")
    axes[0].bar(x + w, top_df["pr_auc"], w, label="PR-AUC")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(top_df["model"], rotation=35, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title(f"{level} Model Comparison")
    axes[0].legend(fontsize=8)

    # 2. PR & ROC curves for top 3 models
    for mname in top_df["model"].head(3):
        prec, rec, _ = precision_recall_curve(y_true, oof_probs[mname])
        axes[1].plot(rec, prec, label=f"{mname} (AP={average_precision_score(y_true, oof_probs[mname]):.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"{level} Precision-Recall Curve")
    axes[1].legend(fontsize=8)

    # 3. Confusion Matrix for best model
    cm = confusion_matrix(y_true, oof_preds[top_model], labels=[0, 1])
    axes[2].imshow(cm, cmap="Blues")
    for (i, j), val in np.ndenumerate(cm):
        axes[2].text(j, i, str(val), ha="center", va="center", fontsize=11, fontweight="bold")
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Pred 0", "Pred 1"])
    axes[2].set_yticklabels(["True 0", "True 1"])
    axes[2].set_title(f"{level} Best ({top_model}) CM")

    plt.tight_layout()
    plt.savefig(plots_dir / f"{level.lower()}_evaluation.png", dpi=160)
    plt.close(fig)


def main():
    reports_dir = ROOT / "reports"
    plots_dir = reports_dir / "plots"
    l2_models_dir = ROOT / "L2_models"
    l3_models_dir = ROOT / "L3_models"
    for d in (reports_dir, plots_dir, l2_models_dir, l3_models_dir):
        d.mkdir(parents=True, exist_ok=True)

    df_l2 = pd.read_csv(ROOT / "datasets" / "L2" / "combined.csv")
    df_l3 = pd.read_csv(ROOT / "datasets" / "L3" / "combined.csv")

    print("=== L2 Combined Benchmark ===", flush=True)
    l2_comb_df, l2_probs, l2_preds = run_benchmark(df_l2, L2_ALL_FEATURES, "state_frame", "L2", "Combined", use_loso=False)
    print(l2_comb_df.to_string(index=False))

    print("\n=== L3 Oracle Combined Benchmark ===", flush=True)
    l3_comb_df, l3_probs, l3_preds = run_benchmark(df_l3, L3_ALL_FEATURES, "final_frame", "L3", "Combined", use_loso=False)
    print(l3_comb_df.to_string(index=False))

    # Domain-specific benchmarks (LOSO per domain)
    domain_rows = [l2_comb_df, l3_comb_df]
    for dom in ["Slides", "Math", "Coding"]:
        sub_l2 = df_l2[df_l2["domain_type"] == dom].reset_index(drop=True)
        sub_l3 = df_l3[df_l3["domain_type"] == dom].reset_index(drop=True)
        d_l2, _, _ = run_benchmark(sub_l2, L2_ALL_FEATURES, "state_frame", "L2", dom, use_loso=True)
        d_l3, _, _ = run_benchmark(sub_l3, L3_ALL_FEATURES, "final_frame", "L3", dom, use_loso=True)
        domain_rows.extend([d_l2, d_l3])

    all_benchmarks = pd.concat(domain_rows, ignore_index=True)
    all_benchmarks.to_csv(reports_dir / "phase3_benchmarks.csv", index=False)

    _save_plots(l2_comb_df, df_l2["state_frame"].values.astype(int), l2_probs, l2_preds, "L2", plots_dir)
    _save_plots(l3_comb_df, df_l3["final_frame"].values.astype(int), l3_probs, l3_preds, "L3", plots_dir)

    # Pick best classical models for E2E and production export
    best_l2_classical = l2_comb_df[l2_comb_df["model"].isin(["ExtraTrees", "XGBoost", "LightGBM", "RandomForest", "DecisionTree", "LogisticRegression"])].iloc[0]["model"]
    best_l3_classical = l3_comb_df[l3_comb_df["model"].isin(["ExtraTrees", "XGBoost", "LightGBM", "RandomForest", "DecisionTree", "LogisticRegression"])].iloc[0]["model"]

    pos_w_l2 = max(1, int(len(df_l2) - df_l2["state_frame"].sum())) / max(1, int(df_l2["state_frame"].sum()))
    pos_w_l3 = max(1, int(len(df_l3) - df_l3["final_frame"].sum())) / max(1, int(df_l3["final_frame"].sum()))
    l2_factory = _make_classical_models(pos_w_l2)[best_l2_classical]
    l3_factory = _make_classical_models(pos_w_l3)[best_l3_classical]

    print(f"\n=== End-to-End (L1 -> L2[{best_l2_classical}] -> L3[{best_l3_classical}]) ===", flush=True)
    e2e_metrics = evaluate_end_to_end(df_l2, df_l3, l2_preds[best_l2_classical], l3_factory)
    print(json.dumps(e2e_metrics, indent=2))
    (reports_dir / "phase3_e2e_metrics.json").write_text(json.dumps(e2e_metrics, indent=2), encoding="utf-8")

    # Fit & save final production models on full combined datasets
    X_l2_full = df_l2[L2_ALL_FEATURES].values.astype(np.float32)
    y_l2_full = df_l2["state_frame"].values.astype(int)
    l2_th = _tune_threshold_inner_cv(l2_factory, X_l2_full, y_l2_full, df_l2["session_id"].values)
    l2_final = clone(l2_factory).fit(X_l2_full, y_l2_full)
    joblib.dump({"model": l2_final, "features": L2_ALL_FEATURES, "threshold": l2_th, "name": best_l2_classical}, l2_models_dir / f"l2_{best_l2_classical.lower()}_combined.joblib")

    X_l3_full = df_l3[L3_ALL_FEATURES].values.astype(np.float32)
    y_l3_full = df_l3["final_frame"].values.astype(int)
    l3_th = _tune_threshold_inner_cv(l3_factory, X_l3_full, y_l3_full, df_l3["session_id"].values)
    l3_final = clone(l3_factory).fit(X_l3_full, y_l3_full)
    joblib.dump({"model": l3_final, "features": L3_ALL_FEATURES, "threshold": l3_th, "name": best_l3_classical}, l3_models_dir / f"l3_{best_l3_classical.lower()}_combined.joblib")

    print(f"\nSaved best models: L2={best_l2_classical} (th={l2_th:.2f}), L3={best_l3_classical} (th={l3_th:.2f})")


if __name__ == "__main__":
    main()

