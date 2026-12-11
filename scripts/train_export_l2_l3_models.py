"""
Fast Production Training & Export Script for All L2 and L3 Models.

Trains and exports all 10 architectures (6 classical + 4 PyTorch sequence RNNs)
across all 4 scopes (combined, slides, math, coding) = 40 L2 + 40 L3 models
into `L2_models/` and `L3_models/` for Live Inference.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.features.l2_extractor import L2_ALL_FEATURES
from modules.features.l3_extractor import L3_ALL_FEATURES
from modules.sequence_models import SequenceModelWrapper

SEQ_CONFIGS: List[Tuple[str, str, bool]] = [
    ("GRU", "GRU", False),
    ("BiGRU", "GRU", True),
    ("LSTM", "LSTM", False),
    ("BiLSTM", "LSTM", True),
]

SCOPES = ["combined", "slides", "math", "coding"]


def _best_f2_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_score = 0.5, -1.0
    for th in np.linspace(0.05, 0.85, 33):
        score = fbeta_score(y_true, (y_prob >= th).astype(int), beta=2.0, zero_division=0)
        if score > best_score:
            best_score = score
            best_th = float(th)
    return best_th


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


def _tune_threshold_inner_cv(base_clf, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    n_groups = len(np.unique(groups))
    n_splits = min(3, n_groups)
    if n_splits < 2:
        return 0.5
    inner_cv = GroupKFold(n_splits=n_splits)
    inner_oof = np.zeros(len(y), dtype=np.float32)
    for i_tr, i_va in inner_cv.split(X, y, groups):
        m = clone(base_clf)
        m.fit(X[i_tr], y[i_tr])
        inner_oof[i_va] = m.predict_proba(X[i_va])[:, 1]
    return _best_f2_threshold(y, inner_oof)


def _tune_seq_threshold_inner_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    rnn_type: str,
    bidirectional: bool,
) -> float:
    n_groups = len(np.unique(groups))
    n_splits = min(3, n_groups)
    if n_splits < 2:
        return 0.5
    inner_cv = GroupKFold(n_splits=n_splits)
    inner_oof = np.zeros(len(y), dtype=np.float32)
    for i_tr, i_va in inner_cv.split(X, y, groups):
        wrapper = SequenceModelWrapper(
            in_dim=X.shape[1],
            hidden_dim=64,
            rnn_type=rnn_type,
            bidirectional=bidirectional,
            epochs=45,
        )
        wrapper.fit_sequences(X[i_tr], y[i_tr], groups[i_tr])
        inner_oof[i_va] = wrapper.predict_proba(X[i_va], session_ids=groups[i_va])[:, 1]
    return _best_f2_threshold(y, inner_oof)


def main() -> None:
    t_total = time.perf_counter()
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    levels = [
        ("L2", "state_frame", L2_ALL_FEATURES, ROOT / "L2_models"),
        ("L3", "final_frame", L3_ALL_FEATURES, ROOT / "L3_models"),
    ]

    manifest_rows = []

    for level_name, target_col, feat_cols, out_dir in levels:
        out_dir.mkdir(parents=True, exist_ok=True)
        for scope in SCOPES:
            csv_path = ROOT / "datasets" / level_name / f"{scope}.csv"
            df = pd.read_csv(csv_path)
            df = df.sort_values(["session_id", "chronological_idx"]).reset_index(drop=True)

            X = df[feat_cols].values.astype(np.float32)
            y = df[target_col].values.astype(int)
            groups = df["session_id"].values
            pos_w = max(1, int(len(y) - y.sum())) / max(1, int(y.sum()))

            for mname, base_clf in _make_classical_models(pos_w).items():
                t0 = time.perf_counter()
                th = _tune_threshold_inner_cv(base_clf, X, y, groups)
                fitted = clone(base_clf).fit(X, y)
                fname = f"{level_name.lower()}_{mname.lower()}_{scope}.joblib"
                joblib.dump(
                    {
                        "model": fitted,
                        "features": feat_cols,
                        "threshold": round(float(th), 4),
                        "name": mname,
                        "scope": scope,
                        "family": "classical",
                    },
                    out_dir / fname,
                )
                elapsed = time.perf_counter() - t0
                print(f"[{level_name} | {scope:8s} | {mname:18s}] th={th:.4f} ({elapsed:.2f}s)", flush=True)
                manifest_rows.append({
                    "level": level_name,
                    "scope": scope,
                    "model": mname,
                    "family": "classical",
                    "threshold": round(float(th), 4),
                    "file": fname,
                    "rows": len(df),
                    "positives": int(y.sum()),
                    "elapsed_sec": round(elapsed, 2),
                })

            for mname, rnn_type, bidir in SEQ_CONFIGS:
                t0 = time.perf_counter()
                th = _tune_seq_threshold_inner_cv(X, y, groups, rnn_type, bidir)
                wrapper = SequenceModelWrapper(
                    in_dim=X.shape[1],
                    hidden_dim=64,
                    rnn_type=rnn_type,
                    bidirectional=bidir,
                    epochs=45,
                )
                wrapper.fit_sequences(X, y, groups)
                fname = f"{level_name.lower()}_{mname.lower()}_{scope}.joblib"
                joblib.dump(
                    {
                        "model": wrapper,
                        "features": feat_cols,
                        "threshold": round(float(th), 4),
                        "name": mname,
                        "scope": scope,
                        "family": "sequence_rnn",
                    },
                    out_dir / fname,
                )
                elapsed = time.perf_counter() - t0
                print(f"[{level_name} | {scope:8s} | {mname:18s}] th={th:.4f} ({elapsed:.2f}s)", flush=True)
                manifest_rows.append({
                    "level": level_name,
                    "scope": scope,
                    "model": mname,
                    "family": "sequence_rnn",
                    "threshold": round(float(th), 4),
                    "file": fname,
                    "rows": len(df),
                    "positives": int(y.sum()),
                    "elapsed_sec": round(elapsed, 2),
                })

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(reports_dir / "exported_l2_l3_models.csv", index=False)
    print(f"\nExported {len(manifest_rows)} models in {time.perf_counter() - t_total:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
