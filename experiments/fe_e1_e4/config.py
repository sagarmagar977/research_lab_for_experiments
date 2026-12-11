"""
Reproducible configuration, fixed session-grouped CV splits, and identical model factories
for controlled Feature Engineering Experiments E1-E4.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache" / "highres_320x180"
OUT_DIR = EXP_DIR / "outputs"
PRED_DIR = OUT_DIR / "predictions"

RANDOM_SEED = 42
N_OUTER_SPLITS = 7
N_INNER_TH_SPLITS = 3
THRESHOLD_GRID = np.linspace(0.05, 0.85, 33)


def get_outer_splits(df: pd.DataFrame, use_loso: bool = False) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return deterministic session-grouped outer splits and assert zero session overlap."""
    groups = df["session_id"].values
    if use_loso:
        cv = LeaveOneGroupOut()
        folds = list(cv.split(df, df.iloc[:, 0].values, groups))
    else:
        cv = StratifiedGroupKFold(n_splits=N_OUTER_SPLITS)
        folds = list(cv.split(df, df["domain_type"].astype(str).values, groups))

    for f_idx, (tr, va) in enumerate(folds):
        tr_s = set(groups[tr])
        va_s = set(groups[va])
        if not tr_s.isdisjoint(va_s):
            raise RuntimeError(f"LEAKAGE DETECTED in fold {f_idx}: overlapping sessions {tr_s & va_s}")
    return folds


def make_experiment_models(pos_weight: float) -> Dict[str, Pipeline]:
    """Identical model factories across all E0-E4 comparisons."""
    return {
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )),
        ]),
        "LightGBM": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", LGBMClassifier(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                verbose=-1,
                n_jobs=4,
            )),
        ]),
    }

