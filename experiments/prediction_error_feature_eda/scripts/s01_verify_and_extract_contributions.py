"""
Step 1: Strict Read-Only Data/Prediction Verification & Exact OOF RF Contribution Extraction.

Scopes covered independently:
  1. L2 E0 Baseline (4,512 samples x 47 features, 21 sessions, 7-fold StratifiedGroupKFold)
  2. L3 Oracle E0 Baseline (1,106 GT state samples x 35 features, 21 sessions, 7-fold SGKF)
  3. L3 Config C End-to-End (2,613 E0-L2-predicted state samples x 51 features, 21 sessions, 7-fold SGKF)

Strict isolation: reads existing datasets, predictions, and saved Config C bundles read-only.
Writes exclusively inside `experiments/prediction_error_feature_eda/`.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, fbeta_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent.parent.parent
EDA_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = EDA_DIR / "cache"
TABLES_DIR = EDA_DIR / "tables"
PLOTS_DIR = EDA_DIR / "plots"
VIS_DIR = EDA_DIR / "visual_review"
REPORTS_DIR = EDA_DIR / "reports"

for d in (CACHE_DIR, TABLES_DIR, PLOTS_DIR, VIS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))

from experiments.fe_e1_e4.config import (
    N_INNER_TH_SPLITS,
    RANDOM_SEED,
    THRESHOLD_GRID,
    get_outer_splits,
)
from modules.features.l2_extractor import L2_ALL_FEATURES
from modules.features.l3_extractor import L3_ALL_FEATURES


def _make_rf_single_job() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=1,
        )),
    ])


def _best_f2_th(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_s = 0.5, -1.0
    for th in THRESHOLD_GRID:
        s = fbeta_score(y_true, (y_prob >= th).astype(int), beta=2.0, zero_division=0)
        if s > best_s:
            best_s, best_th = s, float(th)
    return best_th


def _tune_th_inner_cv(base_clf: Pipeline, X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray) -> float:
    n_splits = min(N_INNER_TH_SPLITS, len(np.unique(g_tr)))
    if n_splits < 2:
        return 0.5
    inner_cv = GroupKFold(n_splits=n_splits)
    inner_oof = np.zeros(len(y_tr), dtype=np.float32)
    for itr, iva in inner_cv.split(X_tr, y_tr, g_tr):
        assert set(g_tr[itr]).isdisjoint(set(g_tr[iva]))
        m = clone(base_clf).fit(X_tr[itr], y_tr[itr])
        inner_oof[iva] = m.predict_proba(X_tr[iva])[:, 1]
    return _best_f2_th(y_tr, inner_oof)


def _compute_native_rf_contributions(
    rf_clf: RandomForestClassifier,
    X_imp: np.ndarray,
    n_features: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Saabas / native tree-path additive contributions for RandomForestClassifier:
      pred_prob[i] == bias[i] + sum_j contrib[i, j]
    Also accumulates parent->child split feature pair counts across all trees.
    """
    n_samples = X_imp.shape[0]
    n_trees = len(rf_clf.estimators_)
    bias = np.zeros(n_samples, dtype=np.float64)
    contrib = np.zeros((n_samples, n_features), dtype=np.float64)
    pair_counts = np.zeros((n_features, n_features), dtype=np.int64)

    for est in rf_clf.estimators_:
        tree = est.tree_
        vals = tree.value[:, 0, :]
        denom = np.maximum(1e-12, vals[:, 0] + vals[:, 1])
        node_prob = vals[:, 1] / denom
        bias += node_prob[0]

        csc = est.decision_path(X_imp).tocsc()
        children_left = tree.children_left
        children_right = tree.children_right
        features = tree.feature

        for u in range(tree.node_count):
            left = children_left[u]
            if left == -1:
                continue
            right = children_right[u]
            feat_u = features[u]

            left_rows = csc[:, left].indices
            if len(left_rows) > 0:
                contrib[left_rows, feat_u] += (node_prob[left] - node_prob[u])
            right_rows = csc[:, right].indices
            if len(right_rows) > 0:
                contrib[right_rows, feat_u] += (node_prob[right] - node_prob[u])

            if children_left[left] != -1:
                pair_counts[feat_u, features[left]] += 1
            if children_left[right] != -1:
                pair_counts[feat_u, features[right]] += 1

    bias /= n_trees
    contrib /= n_trees
    rf_probs = rf_clf.predict_proba(X_imp)[:, 1]
    max_err = float(np.max(np.abs((bias + contrib.sum(axis=1)) - rf_probs)))
    assert max_err < 1e-5, f"Tree-path contribution mismatch: max_err={max_err}"
    return bias, contrib, pair_counts


def _outcome_label(y_true: np.ndarray, y_pred: np.ndarray) -> List[str]:
    return [
        "TP" if (gt == 1 and pr == 1) else ("FP" if (gt == 0 and pr == 1) else ("FN" if (gt == 1 and pr == 0) else "TN"))
        for gt, pr in zip(y_true.tolist(), y_pred.tolist())
    ]


def _build_contrib_df(
    meta_df: pd.DataFrame,
    feat_cols: List[str],
    X_vals: np.ndarray,
    bias: np.ndarray,
    contrib: np.ndarray,
) -> pd.DataFrame:
    out = meta_df.copy()
    out["tree_bias"] = bias
    for j, col in enumerate(feat_cols):
        out[f"val_{col}"] = X_vals[:, j]
    for j, col in enumerate(feat_cols):
        out[f"contrib_{col}"] = contrib[:, j]
    return out


def main() -> None:
    t0 = time.time()

    # 1. Load raw datasets & OOF prediction files
    df_l2 = pd.read_csv(ROOT / "datasets" / "L2" / "combined.csv")
    df_l3_gt = pd.read_csv(ROOT / "datasets" / "L3" / "combined.csv")
    pred_l2_ref = pd.read_csv(ROOT / "experiments" / "fe_e1_e4" / "outputs" / "predictions" / "L2_E0_baseline_RandomForest.csv")
    pred_l3_ref = pd.read_csv(ROOT / "experiments" / "fe_e1_e4" / "outputs" / "predictions" / "L3_E0_baseline_RandomForest.csv")
    oof_c_4512 = pd.read_csv(ROOT / "experiments" / "fp_root_cause_c" / "oof_predictions_4512.csv")
    mat_c_2613 = pd.read_csv(ROOT / "experiments" / "fp_root_cause_c" / "l3_feature_matrix_2613x51.csv")
    npz_c = np.load(ROOT / "experiments" / "fp_root_cause_c" / "l3_tree_contributions_2613x51.npz", allow_pickle=False)

    # 2. Strict key/identifier integrity checks (no index joins)
    assert len(df_l2) == 4512, f"Expected 4512 L2 rows, got {len(df_l2)}"
    assert len(df_l3_gt) == 1106, f"Expected 1106 L3 rows, got {len(df_l3_gt)}"
    assert df_l2["session_id"].nunique() == 21
    assert df_l3_gt["session_id"].nunique() == 21
    assert df_l2.duplicated(subset=["session_id", "frame_filename"]).sum() == 0
    assert df_l3_gt.duplicated(subset=["session_id", "frame_filename"]).sum() == 0
    assert df_l2.duplicated(subset=["session_id", "frame_id"]).sum() == 0
    assert df_l3_gt.duplicated(subset=["session_id", "frame_id"]).sum() == 0
    assert pred_l2_ref.duplicated(subset=["session_id", "frame_filename"]).sum() == 0
    assert pred_l3_ref.duplicated(subset=["session_id", "frame_filename"]).sum() == 0
    assert oof_c_4512.duplicated(subset=["session_id", "frame_filename"]).sum() == 0
    assert mat_c_2613.duplicated(subset=["session_id", "frame_filename"]).sum() == 0

    # Verify all 4,512 candidate frame JPGs exist on disk
    img_paths = [
        str(ROOT / "sessions" / sid / "candidate_frames" / fn)
        for sid, fn in zip(df_l2["session_id"].tolist(), df_l2["frame_filename"].tolist())
    ]
    missing_imgs = [p for p in img_paths if not os.path.isfile(p)]
    assert not missing_imgs, f"Missing images: {missing_imgs[:3]}"
    df_l2["img_path"] = img_paths

    # Join L2 dataset with L2_E0_baseline_RandomForest & oof_predictions_4512 explicitly by (session_id, frame_filename)
    l2_joined = df_l2.merge(
        pred_l2_ref.rename(columns={"domain_type": "ref_domain_type", "y_true": "ref_y_true", "y_prob": "ref_y_prob", "y_pred": "ref_y_pred", "fold": "ref_fold"}),
        on=["session_id", "frame_filename"],
        how="inner",
        validate="one_to_one",
    ).merge(
        oof_c_4512[[
            "session_id", "frame_filename", "orig_l2_row_idx", "frame_id", "timestamp_sec",
            "fold", "gt_l2_state", "pred_l2_prob", "th_l2", "pred_l2_state",
            "gt_final", "pred_l3_prob", "th_l3", "pred_final", "e2e_group", "pipeline_subgroup",
        ]].rename(columns={"frame_id": "c_frame_id", "timestamp_sec": "c_ts", "fold": "c_fold"}),
        on=["session_id", "frame_filename"],
        how="inner",
        validate="one_to_one",
    )
    assert len(l2_joined) == 4512
    assert (l2_joined["domain_type"] == l2_joined["ref_domain_type"]).all()
    assert (l2_joined["state_frame"] == l2_joined["ref_y_true"]).all()
    assert (l2_joined["state_frame"] == l2_joined["gt_l2_state"]).all()
    assert (l2_joined["frame_id"] == l2_joined["c_frame_id"]).all()
    assert np.max(np.abs(l2_joined["timestamp_sec"] - l2_joined["c_ts"])) < 1e-6
    assert (l2_joined["ref_fold"] == l2_joined["c_fold"]).all()
    assert (l2_joined["ref_y_pred"] == l2_joined["pred_l2_state"]).all()
    assert np.max(np.abs(l2_joined["ref_y_prob"] - l2_joined["pred_l2_prob"])) < 1e-6

    # Verify GT L2 == L3 GT consistency
    l2_pos_keys = set(zip(df_l2[df_l2["state_frame"] == 1]["session_id"], df_l2[df_l2["state_frame"] == 1]["frame_filename"]))
    l3_gt_keys = set(zip(df_l3_gt["session_id"], df_l3_gt["frame_filename"]))
    assert l2_pos_keys == l3_gt_keys, "L2 positive states must match L3 GT rows 1:1"

    # Join L3 GT with L3_E0_baseline_RandomForest explicitly
    l3_joined = df_l3_gt.merge(
        pred_l3_ref.rename(columns={"domain_type": "ref_domain_type", "y_true": "ref_y_true", "y_prob": "ref_y_prob", "y_pred": "ref_y_pred", "fold": "ref_fold"}),
        on=["session_id", "frame_filename"],
        how="inner",
        validate="one_to_one",
    )
    assert len(l3_joined) == 1106
    assert (l3_joined["domain_type"] == l3_joined["ref_domain_type"]).all()
    assert (l3_joined["final_frame"] == l3_joined["ref_y_true"]).all()
    l3_joined["img_path"] = [
        str(ROOT / "sessions" / sid / "candidate_frames" / fn)
        for sid, fn in zip(l3_joined["session_id"].tolist(), l3_joined["frame_filename"].tolist())
    ]

    # 3. Reconstruct L2 E0 7-fold RF & extract native contributions + fold importances + split pairs
    l2_feats = list(L2_ALL_FEATURES)
    assert len(l2_feats) == 47
    folds_l2 = get_outer_splits(l2_joined, use_loso=False)
    X2 = l2_joined[l2_feats].values.astype(np.float32)
    y2 = l2_joined["state_frame"].values.astype(int)
    g2 = l2_joined["session_id"].values

    l2_base = _make_rf_single_job()
    l2_bias = np.zeros(len(l2_joined), dtype=np.float64)
    l2_contrib = np.zeros((len(l2_joined), len(l2_feats)), dtype=np.float64)
    l2_fold_imp = np.zeros((7, len(l2_feats)), dtype=np.float64)
    l2_fold_pairs = np.zeros((7, len(l2_feats), len(l2_feats)), dtype=np.int64)
    l2_ths = {}
    l2_fold_models = []

    for f_idx, (tr, va) in enumerate(folds_l2):
        assert set(g2[tr]).isdisjoint(set(g2[va]))
        assert (l2_joined.iloc[va]["ref_fold"].values == f_idx).all()
        th = _tune_th_inner_cv(l2_base, X2[tr], y2[tr], g2[tr])
        l2_ths[f_idx] = round(th, 4)
        assert abs(th - float(l2_joined.iloc[va]["th_l2"].iloc[0])) < 1e-6

        clf = clone(l2_base).fit(X2[tr], y2[tr])
        X_va_imp = clf.named_steps["imp"].transform(X2[va])
        p_va = clf.predict_proba(X2[va])[:, 1]
        assert np.max(np.abs(p_va - l2_joined.iloc[va]["ref_y_prob"].values)) < 1e-6

        b_va, c_va, pc_va = _compute_native_rf_contributions(clf.named_steps["clf"], X_va_imp, len(l2_feats))
        l2_bias[va] = b_va
        l2_contrib[va] = c_va
        l2_fold_imp[f_idx] = clf.named_steps["clf"].feature_importances_
        l2_fold_pairs[f_idx] = pc_va
        l2_fold_models.append(clf)

    l2_joined["outcome"] = _outcome_label(y2, l2_joined["pred_l2_state"].values)
    l2_joined["propagated_to_l3_fp"] = ((l2_joined["outcome"] == "FP") & (l2_joined["pred_final"] == 1)).astype(int)
    l2_joined["is_lost_l3_final"] = ((l2_joined["outcome"] == "FN") & (l2_joined["gt_final"] == 1)).astype(int)
    tn2, fp2, fn2, tp2 = confusion_matrix(y2, l2_joined["pred_l2_state"].values, labels=[0, 1]).ravel()
    assert (tp2, fp2, fn2, tn2) == (961, 1652, 145, 1754), f"L2 mismatch: {(tp2, fp2, fn2, tn2)}"
    print(f"[Verified] L2 E0: TP={tp2}, FP={fp2}, FN={fn2}, TN={tn2} ({time.time()-t0:.1f}s)")

    # 4. Reconstruct L3 Oracle E0 7-fold RF & extract native contributions + fold importances + split pairs
    l3_feats = list(L3_ALL_FEATURES)
    assert len(l3_feats) == 35
    folds_l3 = get_outer_splits(l3_joined, use_loso=False)
    X3 = l3_joined[l3_feats].values.astype(np.float32)
    y3 = l3_joined["final_frame"].values.astype(int)
    g3 = l3_joined["session_id"].values

    l3_base = _make_rf_single_job()
    l3_bias = np.zeros(len(l3_joined), dtype=np.float64)
    l3_contrib = np.zeros((len(l3_joined), len(l3_feats)), dtype=np.float64)
    l3_fold_imp = np.zeros((7, len(l3_feats)), dtype=np.float64)
    l3_fold_pairs = np.zeros((7, len(l3_feats), len(l3_feats)), dtype=np.int64)
    l3_ths = {}
    l3_th_vec = np.zeros(len(l3_joined), dtype=np.float64)
    l3_fold_models = []

    for f_idx, (tr, va) in enumerate(folds_l3):
        assert set(g3[tr]).isdisjoint(set(g3[va]))
        assert (l3_joined.iloc[va]["ref_fold"].values == f_idx).all()
        th = _tune_th_inner_cv(l3_base, X3[tr], y3[tr], g3[tr])
        l3_ths[f_idx] = round(th, 4)
        l3_th_vec[va] = th

        clf = clone(l3_base).fit(X3[tr], y3[tr])
        X_va_imp = clf.named_steps["imp"].transform(X3[va])
        p_va = clf.predict_proba(X3[va])[:, 1]
        assert np.max(np.abs(p_va - l3_joined.iloc[va]["ref_y_prob"].values)) < 1e-6
        assert ((p_va >= th).astype(int) == l3_joined.iloc[va]["ref_y_pred"].values).all()

        b_va, c_va, pc_va = _compute_native_rf_contributions(clf.named_steps["clf"], X_va_imp, len(l3_feats))
        l3_bias[va] = b_va
        l3_contrib[va] = c_va
        l3_fold_imp[f_idx] = clf.named_steps["clf"].feature_importances_
        l3_fold_pairs[f_idx] = pc_va
        l3_fold_models.append(clf)

    l3_joined["th_l3_oracle"] = l3_th_vec
    l3_joined["outcome"] = _outcome_label(y3, l3_joined["ref_y_pred"].values)
    tn3, fp3, fn3, tp3 = confusion_matrix(y3, l3_joined["ref_y_pred"].values, labels=[0, 1]).ravel()
    assert (tp3, fp3, fn3, tn3) == (340, 105, 54, 607), f"L3 Oracle mismatch: {(tp3, fp3, fn3, tn3)}"
    print(f"[Verified] L3 Oracle E0: TP={tp3}, FP={fp3}, FN={fn3}, TN={tn3} ({time.time()-t0:.1f}s)")

    # 5. Load & verify L3 Config C E2E (2,613 x 51) from saved read-only bundles
    c_feats = npz_c["features"].tolist()
    assert len(c_feats) == 51
    c_bias = npz_c["bias"]
    c_contrib = npz_c["contributions"]
    assert len(mat_c_2613) == 2613 == len(c_contrib)
    assert (mat_c_2613["orig_l2_row_idx"].values == npz_c["orig_l2_row_idx"]).all()
    assert np.max(np.abs((c_bias + c_contrib.sum(axis=1)) - mat_c_2613["pred_l3_prob"].values)) < 1e-5

    c_fold_imp = np.zeros((7, len(c_feats)), dtype=np.float64)
    c_fold_pairs = np.zeros((7, len(c_feats), len(c_feats)), dtype=np.int64)
    c_ths = {}
    for f_idx in range(7):
        bundle = joblib.load(ROOT / "experiments" / "fp_root_cause_c" / "models" / f"fold_{f_idx}_l3_bundle.joblib")
        assert bundle["features"] == c_feats
        c_ths[f_idx] = round(float(bundle["th_l3"]), 4)
        rf_est = bundle["pipeline"].named_steps["clf"]
        c_fold_imp[f_idx] = rf_est.feature_importances_
        for est in rf_est.estimators_:
            tr_obj = est.tree_
            cl, cr, ft = tr_obj.children_left, tr_obj.children_right, tr_obj.feature
            for u in range(tr_obj.node_count):
                if cl[u] != -1:
                    if cl[cl[u]] != -1:
                        c_fold_pairs[f_idx, ft[u], ft[cl[u]]] += 1
                    if cl[cr[u]] != -1:
                        c_fold_pairs[f_idx, ft[u], ft[cr[u]]] += 1

    mat_c_2613["outcome"] = _outcome_label(mat_c_2613["final_frame"].values, mat_c_2613["pred_final"].values)
    tnc, fpc, fnc, tpc = confusion_matrix(mat_c_2613["final_frame"].values, mat_c_2613["pred_final"].values, labels=[0, 1]).ravel()
    assert (tpc, fpc, fnc, tnc) == (305, 668, 63, 1577), f"L3 Config C mismatch: {(tpc, fpc, fnc, tnc)}"
    tne, fpe, fne, tpe = confusion_matrix(l2_joined["gt_final"].values, l2_joined["pred_final"].values, labels=[0, 1]).ravel()
    assert (tpe, fpe, fne, tne) == (305, 668, 89, 3450), f"E2E Config C mismatch: {(tpe, fpe, fne, tne)}"
    print(f"[Verified] L3 Config C: TP={tpc}, FP={fpc}, FN_in_L3={fnc}, TN_in_L3={tnc} | E2E FN={fne} ({time.time()-t0:.1f}s)")

    # 6. Save SHAP/tree-path contribution CSVs
    l2_meta_cols = [
        "session_id", "domain_type", "frame_id", "frame_filename", "timestamp_sec", "chronological_idx",
        "img_path", "ref_fold", "state_frame", "pred_l2_state", "pred_l2_prob", "th_l2", "outcome",
        "propagated_to_l3_fp", "is_lost_l3_final", "gt_final", "pred_final",
    ]
    l2_contrib_df = _build_contrib_df(
        l2_joined[l2_meta_cols].rename(columns={"ref_fold": "fold", "state_frame": "gt_l2_state"}),
        l2_feats, X2, l2_bias, l2_contrib,
    )
    l2_contrib_df.to_csv(TABLES_DIR / "l2_shap_contributions.csv", index=False)

    l3_meta_cols = [
        "session_id", "domain_type", "frame_id", "frame_filename", "timestamp_sec", "chronological_idx",
        "state_idx", "img_path", "ref_fold", "final_frame", "ref_y_pred", "ref_y_prob", "th_l3_oracle", "outcome",
    ]
    l3_contrib_df = _build_contrib_df(
        l3_joined[l3_meta_cols].rename(columns={"ref_fold": "fold", "ref_y_pred": "pred_final", "ref_y_prob": "y_prob"}),
        l3_feats, X3, l3_bias, l3_contrib,
    )
    l3_contrib_df.to_csv(TABLES_DIR / "l3_shap_contributions.csv", index=False)

    c_meta_cols = [
        "orig_l2_row_idx", "session_id", "domain_type", "frame_id", "frame_filename", "timestamp_sec",
        "chronological_idx", "img_path", "fold", "gt_l2_state", "final_frame", "pred_final", "pred_l3_prob", "th_l3", "outcome",
    ]
    c_contrib_df = _build_contrib_df(
        mat_c_2613[c_meta_cols],
        c_feats, mat_c_2613[c_feats].values.astype(np.float32), c_bias, c_contrib,
    )
    c_contrib_df.to_csv(TABLES_DIR / "l3_config_c_shap_contributions.csv", index=False)

    # 7. Save compact NPZ + joblib models for Step 3 interaction PDP + verification report
    np.savez_compressed(
        CACHE_DIR / "extracted_oof_bundle.npz",
        l2_feats=np.array(l2_feats),
        l2_bias=l2_bias,
        l2_contrib=l2_contrib,
        l2_fold_imp=l2_fold_imp,
        l2_fold_pairs=l2_fold_pairs,
        l3_feats=np.array(l3_feats),
        l3_bias=l3_bias,
        l3_contrib=l3_contrib,
        l3_fold_imp=l3_fold_imp,
        l3_fold_pairs=l3_fold_pairs,
        c_feats=np.array(c_feats),
        c_bias=c_bias,
        c_contrib=c_contrib,
        c_fold_imp=c_fold_imp,
        c_fold_pairs=c_fold_pairs,
    )
    joblib.dump({"l2_models": l2_fold_models, "l3_models": l3_fold_models}, CACHE_DIR / "reconstructed_fold_models.joblib")

    verif = {
        "verified": True,
        "runtime_sec": round(time.time() - t0, 2),
        "contribution_method": "Exact Native RandomForest Tree-Path Additive Decomposition (Saabas / TreeInterpreter); shap package not installed in .venv",
        "scopes": {
            "L2_E0_Baseline": {
                "dataset": "datasets/L2/combined.csv",
                "oof_source": "experiments/fe_e1_e4/outputs/predictions/L2_E0_baseline_RandomForest.csv",
                "n_samples": 4512, "n_features": 47, "n_sessions": 21,
                "tp": int(tp2), "fp": int(fp2), "fn": int(fn2), "tn": int(tn2),
                "fold_thresholds": l2_ths,
            },
            "L3_Oracle_E0_Baseline": {
                "dataset": "datasets/L3/combined.csv",
                "oof_source": "experiments/fe_e1_e4/outputs/predictions/L3_E0_baseline_RandomForest.csv",
                "n_samples": 1106, "n_features": 35, "n_sessions": 21,
                "tp": int(tp3), "fp": int(fp3), "fn": int(fn3), "tn": int(tn3),
                "fold_thresholds": l3_ths,
            },
            "L3_ConfigC_E2E": {
                "dataset": "experiments/fp_root_cause_c/l3_feature_matrix_2613x51.csv",
                "oof_source": "experiments/fp_root_cause_c/oof_predictions_4512.csv",
                "n_samples_l3_input": 2613, "n_samples_e2e": 4512, "n_features": 51, "n_sessions": 21,
                "l3_tp": int(tpc), "l3_fp": int(fpc), "l3_fn_in_l3": int(fnc), "l3_tn_in_l3": int(tnc),
                "e2e_tp": int(tpe), "e2e_fp": int(fpe), "e2e_fn": int(fne), "e2e_tn": int(tne),
                "fold_thresholds": c_ths,
            },
        },
        "integrity_checks": {
            "duplicate_keys": 0, "missing_predictions": 0, "missing_images": 0,
            "l2_pos_equals_l3_gt_rows": True, "fold_session_overlap": 0,
        },
    }
    (TABLES_DIR / "dataset_and_prediction_verification.json").write_text(json.dumps(verif, indent=2), encoding="utf-8")

    summary_rows = [
        {"scope": "L2_E0_Baseline", "n_samples": 4512, "n_features": 47, "pos": 1106, "neg": 3406, "tp": int(tp2), "fp": int(fp2), "fn": int(fn2), "tn": int(tn2), "precision": round(tp2/(tp2+fp2), 4), "recall": round(tp2/(tp2+fn2), 4), "f2": round(fbeta_score(y2, l2_joined["pred_l2_state"].values, beta=2.0), 4), "th_mean": round(float(np.mean(list(l2_ths.values()))), 4)},
        {"scope": "L3_Oracle_E0_Baseline", "n_samples": 1106, "n_features": 35, "pos": 394, "neg": 712, "tp": int(tp3), "fp": int(fp3), "fn": int(fn3), "tn": int(tn3), "precision": round(tp3/(tp3+fp3), 4), "recall": round(tp3/(tp3+fn3), 4), "f2": round(fbeta_score(y3, l3_joined["ref_y_pred"].values, beta=2.0), 4), "th_mean": round(float(np.mean(list(l3_ths.values()))), 4)},
        {"scope": "L3_ConfigC_L3_Input", "n_samples": 2613, "n_features": 51, "pos": 368, "neg": 2245, "tp": int(tpc), "fp": int(fpc), "fn": int(fnc), "tn": int(tnc), "precision": round(tpc/(tpc+fpc), 4), "recall": round(tpc/(tpc+fnc), 4), "f2": round(fbeta_score(mat_c_2613["final_frame"].values, mat_c_2613["pred_final"].values, beta=2.0), 4), "th_mean": round(float(np.mean(list(c_ths.values()))), 4)},
        {"scope": "L3_ConfigC_E2E", "n_samples": 4512, "n_features": 51, "pos": 394, "neg": 4118, "tp": int(tpe), "fp": int(fpe), "fn": int(fne), "tn": int(tne), "precision": round(tpe/(tpe+fpe), 4), "recall": round(tpe/(tpe+fne), 4), "f2": round(fbeta_score(l2_joined["gt_final"].values, l2_joined["pred_final"].values, beta=2.0), 4), "th_mean": round(float(np.mean(list(c_ths.values()))), 4)},
    ]
    pd.DataFrame(summary_rows).to_csv(TABLES_DIR / "verification_summary.csv", index=False)
    print("Step 1 complete. Outputs saved to", TABLES_DIR)


if __name__ == "__main__":
    main()
