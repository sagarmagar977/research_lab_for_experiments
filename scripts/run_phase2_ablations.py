"""
Phase 2 Feature-Family Ablation Runner (L2 & L3).

Uses 7-fold StratifiedGroupKFold (grouped by `session_id`, stratified by `domain_type`)
so every fold holds out unseen sessions across Slides, Math, and Coding with zero leakage.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.features.l2_extractor import L2_FEATURE_GROUPS
from modules.features.l3_extractor import L3_FEATURE_GROUPS


def _make_models(pos_weight: float) -> Dict[str, object]:
    return {
        "ExtraTrees": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1)),
        ]),
        "XGBoost": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=4,
            )),
        ]),
        "LightGBM": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", LGBMClassifier(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
                n_jobs=4,
            )),
        ]),
        "LogReg": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
    }


def _best_f2_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_score = 0.5, -1.0
    for th in np.linspace(0.15, 0.85, 29):
        score = fbeta_score(y_true, (y_prob >= th).astype(int), beta=2.0, zero_division=0)
        if score > best_score:
            best_score = score
            best_th = float(th)
    return best_th


def evaluate_ablation(
    df: pd.DataFrame,
    target_col: str,
    feature_groups: Dict[str, List[str]],
    n_splits: int = 7,
) -> pd.DataFrame:
    y = df[target_col].values.astype(int)
    groups = df["session_id"].values
    strata = df["domain_type"].astype(str).values
    cv = StratifiedGroupKFold(n_splits=n_splits)
    folds = list(cv.split(df, strata, groups))

    rows = []
    for group_name, feat_cols in feature_groups.items():
        X = df[feat_cols].values.astype(np.float32)
        pos_cnt = max(1, int(y.sum()))
        neg_cnt = max(1, int(len(y) - pos_cnt))
        pos_weight = neg_cnt / pos_cnt

        for model_name, base_model in _make_models(pos_weight).items():
            oof_prob = np.zeros(len(df), dtype=np.float32)
            oof_pred_tuned = np.zeros(len(df), dtype=int)

            for tr_idx, va_idx in folds:
                from sklearn.base import clone
                clf = clone(base_model)
                clf.fit(X[tr_idx], y[tr_idx])
                tr_prob = clf.predict_proba(X[tr_idx])[:, 1]
                th = _best_f2_threshold(y[tr_idx], tr_prob)
                va_prob = clf.predict_proba(X[va_idx])[:, 1]
                oof_prob[va_idx] = va_prob
                oof_pred_tuned[va_idx] = (va_prob >= th).astype(int)

            oof_pred_05 = (oof_prob >= 0.5).astype(int)
            rows.append({
                "feature_group": group_name,
                "num_features": len(feat_cols),
                "model": model_name,
                "f2_tuned": round(float(fbeta_score(y, oof_pred_tuned, beta=2.0, zero_division=0)), 4),
                "f1_tuned": round(float(f1_score(y, oof_pred_tuned, zero_division=0)), 4),
                "recall_tuned": round(float(recall_score(y, oof_pred_tuned, zero_division=0)), 4),
                "precision_tuned": round(float(precision_score(y, oof_pred_tuned, zero_division=0)), 4),
                "f2_at_05": round(float(fbeta_score(y, oof_pred_05, beta=2.0, zero_division=0)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_prob)), 4),
                "roc_auc": round(float(roc_auc_score(y, oof_prob)), 4),
            })

    return pd.DataFrame(rows).sort_values(["feature_group", "f2_tuned"], ascending=[True, False])


def main():
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_l2 = pd.read_csv(ROOT / "datasets" / "L2" / "combined.csv")
    df_l3 = pd.read_csv(ROOT / "datasets" / "L3" / "combined.csv")

    print("=== Running Phase 2 L2 Ablation (7-fold StratifiedGroupKFold) ===", flush=True)
    res_l2 = evaluate_ablation(df_l2, "state_frame", L2_FEATURE_GROUPS, n_splits=7)
    res_l2.to_csv(reports_dir / "phase2_l2_ablation.csv", index=False)
    print(res_l2.to_string(index=False))

    print("\n=== Running Phase 2 L3 Ablation (7-fold StratifiedGroupKFold) ===", flush=True)
    res_l3 = evaluate_ablation(df_l3, "final_frame", L3_FEATURE_GROUPS, n_splits=7)
    res_l3.to_csv(reports_dir / "phase2_l3_ablation.csv", index=False)
    print(res_l3.to_string(index=False))


if __name__ == "__main__":
    main()

