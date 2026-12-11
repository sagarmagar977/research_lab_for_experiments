"""
Phase 4: Controlled Standalone L2 Candidate Evaluation (7-fold StratifiedGroupKFold).

Strictly isolated under `experiments/l2_root_cause/`.
Asserts exact A0_E0_Baseline reproduction: TP=961, FP=1652, FN=145, TN=1754, lost_l3_finals=26.
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

ROOT = Path(r"z:\reboot thesis\candidate frame selction lab")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.fe_e1_e4.config import (
    N_INNER_TH_SPLITS,
    THRESHOLD_GRID,
    get_outer_splits,
    make_experiment_models,
)

OUT_DIR = ROOT / "experiments" / "l2_root_cause"


def _best_fbeta_th(y_true: np.ndarray, y_prob: np.ndarray, beta: float = 2.0) -> float:
    best_th, best_s = 0.5, -1.0
    for th in THRESHOLD_GRID:
        s = fbeta_score(y_true, (y_prob >= th).astype(int), beta=beta, zero_division=0)
        if s > best_s:
            best_s, best_th = s, float(th)
    return best_th


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray, gt_final: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    spec = float(tn / max(1, tn + fp))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    f2 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    tot_finals = int(gt_final.sum())
    retained_finals = int(((gt_final == 1) & (y_pred == 1)).sum())
    lost_finals = int(((gt_final == 1) & (y_pred == 0)).sum())
    return {
        "n": int(len(y_true)),
        "pos_gt": int(y_true.sum()),
        "pred_pos": int(y_pred.sum()),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Precision": prec,
        "Recall": rec,
        "Specificity": spec,
        "F1": f1,
        "F2": f2,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,
        "gt_l3_total": tot_finals,
        "gt_l3_retained": retained_finals,
        "lost_l3_finals": lost_finals,
    }


def _eval_unified_single_th(
    df: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feat_cols: List[str],
    base_rf,
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["state_frame"].to_numpy(dtype=np.int64)
    g = df["session_id"].to_numpy()
    gt_final = df["gt_final"].to_numpy(dtype=np.int64)

    oof_prob = np.zeros(len(df), dtype=np.float64)
    oof_pred = np.zeros(len(df), dtype=np.int64)
    fold_rows: List[Dict] = []

    for f_idx, (tr, va) in enumerate(folds, start=1):
        assert set(g[tr]).isdisjoint(set(g[va]))
        inner_cv = GroupKFold(n_splits=min(N_INNER_TH_SPLITS, len(np.unique(g[tr]))))
        inner_oof = np.zeros(len(tr), dtype=np.float64)
        for itr, iva in inner_cv.split(X[tr], y[tr], g[tr]):
            assert set(g[tr][itr]).isdisjoint(set(g[tr][iva]))
            m_in = clone(base_rf).fit(X[tr][itr], y[tr][itr])
            inner_oof[iva] = m_in.predict_proba(X[tr][iva])[:, 1]
        th = _best_fbeta_th(y[tr], inner_oof, beta=2.0)

        m = clone(base_rf).fit(X[tr], y[tr])
        probs = m.predict_proba(X[va])[:, 1]
        preds = (probs >= th).astype(np.int64)
        oof_prob[va] = probs
        oof_pred[va] = preds

        fm = _compute_metrics(y[va], probs, preds, gt_final[va])
        fm["fold"] = f_idx
        fm["th_mean"] = th
        fold_rows.append(fm)

    return oof_prob, oof_pred, fold_rows


def _eval_unified_domain_th(
    df: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feat_cols: List[str],
    base_rf,
    domain_betas: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["state_frame"].to_numpy(dtype=np.int64)
    g = df["session_id"].to_numpy()
    dom = df["domain_type"].to_numpy()
    gt_final = df["gt_final"].to_numpy(dtype=np.int64)

    oof_prob = np.zeros(len(df), dtype=np.float64)
    oof_pred = np.zeros(len(df), dtype=np.int64)
    fold_rows: List[Dict] = []

    for f_idx, (tr, va) in enumerate(folds, start=1):
        assert set(g[tr]).isdisjoint(set(g[va]))
        inner_cv = GroupKFold(n_splits=min(N_INNER_TH_SPLITS, len(np.unique(g[tr]))))
        inner_oof = np.zeros(len(tr), dtype=np.float64)
        for itr, iva in inner_cv.split(X[tr], y[tr], g[tr]):
            assert set(g[tr][itr]).isdisjoint(set(g[tr][iva]))
            m_in = clone(base_rf).fit(X[tr][itr], y[tr][itr])
            inner_oof[iva] = m_in.predict_proba(X[tr][iva])[:, 1]

        dom_ths: Dict[str, float] = {}
        for d_name, beta in domain_betas.items():
            mask = dom[tr] == d_name
            dom_ths[d_name] = _best_fbeta_th(y[tr][mask], inner_oof[mask], beta=beta)

        m = clone(base_rf).fit(X[tr], y[tr])
        probs = m.predict_proba(X[va])[:, 1]
        preds = np.zeros(len(va), dtype=np.int64)
        for idx_local, d_val in enumerate(dom[va]):
            preds[idx_local] = int(probs[idx_local] >= dom_ths[d_val])

        oof_prob[va] = probs
        oof_pred[va] = preds

        fm = _compute_metrics(y[va], probs, preds, gt_final[va])
        fm["fold"] = f_idx
        fm["th_mean"] = float(np.mean(list(dom_ths.values())))
        fold_rows.append(fm)

    return oof_prob, oof_pred, fold_rows


def _eval_separate_domain_rf(
    df: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feat_cols: List[str],
    base_rf,
    domain_betas: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["state_frame"].to_numpy(dtype=np.int64)
    g = df["session_id"].to_numpy()
    dom = df["domain_type"].to_numpy()
    gt_final = df["gt_final"].to_numpy(dtype=np.int64)

    oof_prob = np.zeros(len(df), dtype=np.float64)
    oof_pred = np.zeros(len(df), dtype=np.int64)
    fold_rows: List[Dict] = []

    for f_idx, (tr, va) in enumerate(folds, start=1):
        assert set(g[tr]).isdisjoint(set(g[va]))
        probs_va = np.zeros(len(va), dtype=np.float64)
        preds_va = np.zeros(len(va), dtype=np.int64)
        ths_used = []

        for d_name, beta in domain_betas.items():
            tr_d = tr[dom[tr] == d_name]
            va_d_mask = dom[va] == d_name
            va_d = va[va_d_mask]
            if len(va_d) == 0:
                continue

            inner_cv = GroupKFold(n_splits=min(N_INNER_TH_SPLITS, len(np.unique(g[tr_d]))))
            inner_oof = np.zeros(len(tr_d), dtype=np.float64)
            for itr, iva in inner_cv.split(X[tr_d], y[tr_d], g[tr_d]):
                assert set(g[tr_d][itr]).isdisjoint(set(g[tr_d][iva]))
                m_in = clone(base_rf).fit(X[tr_d][itr], y[tr_d][itr])
                inner_oof[iva] = m_in.predict_proba(X[tr_d][iva])[:, 1]
            th_d = _best_fbeta_th(y[tr_d], inner_oof, beta=beta)
            ths_used.append(th_d)

            m_d = clone(base_rf).fit(X[tr_d], y[tr_d])
            p_d = m_d.predict_proba(X[va_d])[:, 1]
            probs_va[va_d_mask] = p_d
            preds_va[va_d_mask] = (p_d >= th_d).astype(np.int64)

        oof_prob[va] = probs_va
        oof_pred[va] = preds_va

        fm = _compute_metrics(y[va], probs_va, preds_va, gt_final[va])
        fm["fold"] = f_idx
        fm["th_mean"] = float(np.mean(ths_used))
        fold_rows.append(fm)

    return oof_prob, oof_pred, fold_rows


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(OUT_DIR / "phase3_l2_exp_features_4512.csv")
    df_ref = pd.read_csv(OUT_DIR / "l2_oof_enriched_4512.csv", usecols=["session_id", "frame_id", "gt_final"])
    assert (df["session_id"].values == df_ref["session_id"].values).all()
    assert (df["frame_id"].values == df_ref["frame_id"].values).all()
    df["gt_final"] = df_ref["gt_final"].to_numpy(dtype=np.int64)

    manifest = json.loads((OUT_DIR / "phase3_feature_manifest.json").read_text(encoding="utf-8"))
    e0_cols = manifest["e0_features_47"]
    b0_cols = manifest["b0_clean_52"]
    f1 = manifest["F1_Temporal_Settling"]
    f2 = manifest["F2_Content_AddDel_Broll"]
    f3 = manifest["F3_Coding_Active_Settling"]
    f4 = manifest["F4_MathSlide_Region_320"]
    c3_cols = b0_cols + f1 + f2 + f3 + f4

    folds = get_outer_splits(df, use_loso=False)
    base_rf = make_experiment_models(1.0)["RandomForest"]

    configs = [
        ("A0_E0_Baseline", "unified", e0_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("B0_E0_Clean", "unified", b0_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("B1_Clean_F1_Settling", "unified", b0_cols + f1, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("B2_Clean_F2_ContentBroll", "unified", b0_cols + f2, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("B3_Clean_F3_Coding", "unified", b0_cols + f3, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("B4_Clean_F4_Region320", "unified", b0_cols + f4, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("C1_Clean_F1_F2", "unified", b0_cols + f1 + f2, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("C2_Clean_F1_F2_F4", "unified", b0_cols + f1 + f2 + f4, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("C3_Clean_All_F1_F4", "unified", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("D1_C3_DomainTh_F2", "domain_th", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("D2_C3_DomainTh_CodingF15", "domain_th", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 1.5}),
        ("D3_C3_DomainTh_CodingF125", "domain_th", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 1.25}),
        ("D4_SepDomainRF_F2", "sep_rf", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 2.0}),
        ("D5_SepDomainRF_CodingF15", "sep_rf", c3_cols, {"Slides": 2.0, "Math": 2.0, "Coding": 1.5}),
    ]

    y = df["state_frame"].to_numpy(dtype=np.int64)
    gt_final = df["gt_final"].to_numpy(dtype=np.int64)

    comp_rows = []
    dom_rows = []
    sess_rows = []
    fold_all_rows = []
    oof_dict: Dict[str, np.ndarray] = {}

    for name, mode, cols, dom_betas in configs:
        t_cfg = time.time()
        if mode == "unified":
            oof_prob, oof_pred, f_rows = _eval_unified_single_th(df, folds, cols, base_rf)
        elif mode == "domain_th":
            oof_prob, oof_pred, f_rows = _eval_unified_domain_th(df, folds, cols, base_rf, dom_betas)
        else:
            oof_prob, oof_pred, f_rows = _eval_separate_domain_rf(df, folds, cols, base_rf, dom_betas)

        oof_dict[f"{name}__prob"] = oof_prob.astype(np.float32)
        oof_dict[f"{name}__pred"] = oof_pred.astype(np.int8)

        agg = _compute_metrics(y, oof_prob, oof_pred, gt_final)
        df_f = pd.DataFrame(f_rows)
        df_f["config"] = name
        fold_all_rows.extend(df_f.to_dict("records"))

        if name == "A0_E0_Baseline":
            assert agg["TP"] == 961 and agg["FP"] == 1652 and agg["FN"] == 145 and agg["TN"] == 1754, f"A0 mismatch: {agg}"
            assert agg["lost_l3_finals"] == 26, f"A0 lost_l3_finals mismatch: {agg}"

        row = {
            "config": name,
            "mode": mode,
            "n_features": len(cols),
            **agg,
            "fold_F2_mean": float(df_f["F2"].mean()),
            "fold_F2_std": float(df_f["F2"].std(ddof=1)),
            "fold_Prec_mean": float(df_f["Precision"].mean()),
            "fold_Prec_std": float(df_f["Precision"].std(ddof=1)),
            "fold_Rec_mean": float(df_f["Recall"].mean()),
            "fold_Rec_std": float(df_f["Recall"].std(ddof=1)),
            "runtime_sec": round(time.time() - t_cfg, 2),
        }
        comp_rows.append(row)
        print(
            f"[{name}] Prec={agg['Precision']:.4f} Rec={agg['Recall']:.4f} Spec={agg['Specificity']:.4f} "
            f"F1={agg['F1']:.4f} F2={agg['F2']:.4f} PR_AUC={agg['PR_AUC']:.4f} "
            f"TP={agg['TP']} FP={agg['FP']} FN={agg['FN']} lost_L3={agg['lost_l3_finals']} ({time.time()-t_cfg:.1f}s)"
        )

        for d_name, grp in df.groupby("domain_type", sort=False):
            idx = grp.index.to_numpy()
            dm = _compute_metrics(y[idx], oof_prob[idx], oof_pred[idx], gt_final[idx])
            dm["config"] = name
            dm["domain_type"] = d_name
            dom_rows.append(dm)

        for sid, grp in df.groupby("session_id", sort=False):
            idx = grp.index.to_numpy()
            sm = _compute_metrics(y[idx], oof_prob[idx], oof_pred[idx], gt_final[idx])
            sm["config"] = name
            sm["session_id"] = sid
            sm["domain_type"] = str(grp["domain_type"].iloc[0])
            sess_rows.append(sm)

    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "phase4_l2_comparison.csv", index=False)
    pd.DataFrame(dom_rows).to_csv(OUT_DIR / "phase4_l2_per_domain.csv", index=False)
    pd.DataFrame(sess_rows).to_csv(OUT_DIR / "phase4_l2_per_session.csv", index=False)
    pd.DataFrame(fold_all_rows).to_csv(OUT_DIR / "phase4_l2_fold_metrics.csv", index=False)
    np.savez_compressed(OUT_DIR / "phase4_l2_oof_preds.npz", **oof_dict)
    print(f"Step 4 complete in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()

