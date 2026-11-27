import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

proj_dir = r"f:\THESIS\prototype for thesis\candidate frame selction lab"
scratch_dir = r"C:\Users\S-A-G-A-R\.gemini\antigravity-ide\brain\a1ca5caf-a10f-4c08-9097-67719a8713ce\scratch"
sys.path.append(proj_dir)
sys.path.append(scratch_dir)

from audit_dataset import dataset_records, curated_sessions

# Build dataframe
records_meta = [r[0] for r in dataset_records]
df_all = pd.DataFrame(records_meta)
y_all = df_all['is_gt'].values
sessions_all = df_all['session'].values

# Define candidate scalar features
candidate_features = [
    'token_count', 'unique_token_count', 'spatial_cells_count', 'quality_score',
    'd_ssim', 'ocr_loss', 'mean_5_d_ssim', 'std_5_d_ssim', 'mean_5_ocr_loss', 'std_5_ocr_loss',
    'z_d_ssim', 'z_ocr_loss', 'is_e1', 'is_b6'
]

# Feature families
families = {
    'OCR / Content': ['token_count', 'unique_token_count', 'ocr_loss', 'mean_5_ocr_loss', 'std_5_ocr_loss', 'z_ocr_loss'],
    'Spatial / Layout': ['spatial_cells_count'],
    'Image Quality': ['quality_score'],
    'Visual Change': ['d_ssim', 'mean_5_d_ssim', 'std_5_d_ssim', 'z_d_ssim'],
    'Provenance / Baselines': ['is_e1', 'is_b6'],
    'Causal Physical Features Only (No Provenance)': [
        'token_count', 'unique_token_count', 'spatial_cells_count', 'quality_score',
        'd_ssim', 'ocr_loss', 'mean_5_d_ssim', 'std_5_d_ssim', 'mean_5_ocr_loss', 'std_5_ocr_loss',
        'z_d_ssim', 'z_ocr_loss'
    ]
}

def run_loso_eval(feature_names, budget=254):
    X = df_all[feature_names].values
    if X.ndim == 1:
        X = X.reshape(-1, 1)
        
    probs = np.zeros(len(y_all))
    unique_s = np.unique(sessions_all)
    
    for test_s in unique_s:
        train_mask = (sessions_all != test_s)
        test_mask = (sessions_all == test_s)
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_mask])
        X_test = scaler.transform(X[test_mask])
        
        clf = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
        clf.fit(X_train, y_all[train_mask])
        probs[test_mask] = clf.predict_proba(X_test)[:, 1]
        
    roc_auc = roc_auc_score(y_all, probs)
    pr_auc = average_precision_score(y_all, probs)
    
    # Budget K=254 evaluation
    top_k_idx = np.argsort(probs)[::-1][:budget]
    sel_mask = np.zeros(len(y_all), dtype=bool)
    sel_mask[top_k_idx] = True
    tp = int(y_all[sel_mask].sum())
    fp = int(sel_mask.sum() - tp)
    fn = int(y_all.sum() - tp)
    prec = tp / budget
    rec = tp / int(y_all.sum())
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    
    # Per-session metrics
    per_s = {}
    for s in curated_sessions:
        s_mask = (sessions_all == s)
        s_y = y_all[s_mask]
        s_p = probs[s_mask]
        s_auc = roc_auc_score(s_y, s_p) if len(np.unique(s_y)) > 1 else 0.5
        s_sel = sel_mask & s_mask
        s_tp = int(y_all[s_sel].sum())
        s_cand = int(s_sel.sum())
        s_prec = s_tp / s_cand if s_cand > 0 else 0.0
        s_rec = s_tp / int(s_y.sum()) if s_y.sum() > 0 else 0.0
        s_f1 = 2 * s_prec * s_rec / (s_prec + s_rec) if (s_prec + s_rec) > 0 else 0.0
        per_s[s] = {'auc': round(s_auc, 4), 'tp': s_tp, 'cand': s_cand, 'prec': round(s_prec, 4), 'rec': round(s_rec, 4), 'f1': round(s_f1, 4)}
        
    return {
        'roc_auc': round(roc_auc, 4),
        'pr_auc': round(pr_auc, 4),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'prec': round(prec, 4),
        'rec': round(rec, 4),
        'f1': round(f1, 4),
        'per_session': per_s,
        'oof_probs': probs
    }

ablation_results = []

# 1. Full reference model
res_full = run_loso_eval(candidate_features)
ablation_results.append({
    'Experiment': 'Reference: All 14 Scalar Features',
    'Features_Count': len(candidate_features),
    **{k: v for k, v in res_full.items() if k != 'per_session' and k != 'oof_probs'}
})
print(f"Reference All 14: ROC-AUC={res_full['roc_auc']}, PR-AUC={res_full['pr_auc']}, F1@254={res_full['f1']}, TP={res_full['tp']}")

# 2. Individual feature evaluation
print("\n--- Evaluating Individual Features ---")
for feat in candidate_features:
    res = run_loso_eval([feat])
    ablation_results.append({
        'Experiment': f'Single: {feat}',
        'Features_Count': 1,
        **{k: v for k, v in res.items() if k != 'per_session' and k != 'oof_probs'}
    })
    print(f"  {feat:25s} | ROC-AUC={res['roc_auc']:.4f} | PR-AUC={res['pr_auc']:.4f} | TP@254={res['tp']:2d} | F1@254={res['f1']:.4f}")

# 3. Family evaluation
print("\n--- Evaluating Feature Families ---")
for fam_name, fam_feats in families.items():
    res = run_loso_eval(fam_feats)
    ablation_results.append({
        'Experiment': f'Family: {fam_name}',
        'Features_Count': len(fam_feats),
        **{k: v for k, v in res.items() if k != 'per_session' and k != 'oof_probs'}
    })
    print(f"  {fam_name:35s} | ROC-AUC={res['roc_auc']:.4f} | PR-AUC={res['pr_auc']:.4f} | TP@254={res['tp']:2d} | F1@254={res['f1']:.4f}")

# 4. Leave-one-feature-out ablation
print("\n--- Leave-One-Feature-Out Ablation ---")
for feat in candidate_features:
    subset = [f for f in candidate_features if f != feat]
    res = run_loso_eval(subset)
    delta_auc = round(res['roc_auc'] - res_full['roc_auc'], 4)
    ablation_results.append({
        'Experiment': f'Leave-out: {feat}',
        'Features_Count': len(subset),
        'Delta_AUC': delta_auc,
        **{k: v for k, v in res.items() if k != 'per_session' and k != 'oof_probs'}
    })
    print(f"  Omit {feat:20s} | ROC-AUC={res['roc_auc']:.4f} (d={delta_auc:+.4f}) | TP@254={res['tp']:2d} | F1@254={res['f1']:.4f}")

out_csv = os.path.join(scratch_dir, "scalar_feature_ablation.csv")
pd.DataFrame(ablation_results).to_csv(out_csv, index=False)
print(f"\nAblation table exported to {out_csv}")
