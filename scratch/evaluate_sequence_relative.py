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
sessions_dir = os.path.join(proj_dir, "sessions")
sys.path.append(proj_dir)
sys.path.append(scratch_dir)

# Load dataset
csv_path = os.path.join(scratch_dir, "sequence_relative_features_dataset.csv")
df_all = pd.read_csv(csv_path)

from audit_dataset import curated_sessions, all_gt

# Also load C3 candidate membership
with open(os.path.join(scratch_dir, "mmr_diff_results.csv"), 'r') as f:
    pass

from experiment_mmr_diff import c3_by_session, get_similarity, total_l2_frames

c3_uids = set(r['uid'] for recs in c3_by_session.values() for r in recs)
df_all['is_c3'] = df_all['uid'].apply(lambda x: int(x in c3_uids))
df_all['is_e1'] = df_all['uid'].apply(lambda x: int(any(r['uid'] == x and r['is_e1'] for recs in c3_by_session.values() for r in recs)))
df_all['is_b6'] = df_all['uid'].apply(lambda x: int(any(r['uid'] == x and r['is_b6'] for recs in c3_by_session.values() for r in recs)))

y_all = df_all['is_gt'].values
sessions_all = df_all['session'].values

# Define feature sets
feat_sets = {
    'Rep_A_Physical_Scalars': [
        'token_count', 'unique_token_count', 'spatial_cells_count', 'quality_score',
        'd_ssim', 'ocr_loss', 'mean_5_d_ssim', 'std_5_d_ssim', 'mean_5_ocr_loss', 'std_5_ocr_loss',
        'z_d_ssim', 'z_ocr_loss'
    ],
    'Rep_A_plus_Provenance': [
        'token_count', 'unique_token_count', 'spatial_cells_count', 'quality_score',
        'd_ssim', 'ocr_loss', 'mean_5_d_ssim', 'std_5_d_ssim', 'mean_5_ocr_loss', 'std_5_ocr_loss',
        'z_d_ssim', 'z_ocr_loss', 'is_e1', 'is_b6'
    ],
    'Rep_B_Sequence_Relative': [
        'is_group_start', 'delta_tokens_added', 'delta_tokens_removed', 'delta_tokens_net',
        'token_jaccard_dist_prev', 'spatial_cells_added', 'spatial_iou_dist_prev', 'vit_dist_prev',
        'time_diff_prev', 'cum_group_tokens_added', 'cum_group_cells_added', 'cum_group_token_novelty_ratio'
    ],
    'Rep_C_Combined_Causal': [
        'token_count', 'unique_token_count', 'spatial_cells_count', 'quality_score',
        'd_ssim', 'ocr_loss', 'mean_5_d_ssim', 'std_5_d_ssim', 'mean_5_ocr_loss', 'std_5_ocr_loss',
        'z_d_ssim', 'z_ocr_loss',
        'is_group_start', 'delta_tokens_added', 'delta_tokens_removed', 'delta_tokens_net',
        'token_jaccard_dist_prev', 'spatial_cells_added', 'spatial_iou_dist_prev', 'vit_dist_prev',
        'time_diff_prev', 'cum_group_tokens_added', 'cum_group_cells_added', 'cum_group_token_novelty_ratio'
    ],
    'Rep_D_Combined_plus_NonCausal': [
        'token_count', 'unique_token_count', 'spatial_cells_count', 'quality_score',
        'd_ssim', 'ocr_loss', 'mean_5_d_ssim', 'std_5_d_ssim', 'mean_5_ocr_loss', 'std_5_ocr_loss',
        'z_d_ssim', 'z_ocr_loss',
        'is_group_start', 'delta_tokens_added', 'delta_tokens_removed', 'delta_tokens_net',
        'token_jaccard_dist_prev', 'spatial_cells_added', 'spatial_iou_dist_prev', 'vit_dist_prev',
        'time_diff_prev', 'cum_group_tokens_added', 'cum_group_cells_added', 'cum_group_token_novelty_ratio',
        'non_causal_token_ratio_to_group_max'
    ]
}

# Run LOSO-CV for each representation
oof_probs_by_rep = {}
cv_metrics = []

for rep_name, feats in feat_sets.items():
    X = df_all[feats].values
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
    oof_probs_by_rep[rep_name] = probs
    
    row_cv = {
        'Representation': rep_name,
        'Num_Features': len(feats),
        'ROC_AUC': round(roc_auc, 4),
        'PR_AUC': round(pr_auc, 4)
    }
    
    for s in curated_sessions:
        s_mask = (sessions_all == s)
        s_y = y_all[s_mask]
        s_p = probs[s_mask]
        s_auc = roc_auc_score(s_y, s_p) if len(np.unique(s_y)) > 1 else 0.5
        row_cv[f'{s}_AUC'] = round(s_auc, 4)
        
    cv_metrics.append(row_cv)
    print(f"{rep_name:30s} | ROC-AUC = {roc_auc:.4f} | PR-AUC = {pr_auc:.4f}")

df_cv = pd.DataFrame(cv_metrics)
out_cv_csv = os.path.join(scratch_dir, "sequence_relative_cv_metrics.csv")
df_cv.to_csv(out_cv_csv, index=False)

# Evaluation at Budget K = 254 (Full Level 2 vs C3)
# Also evaluate MMR with Classifier Relevance!
def eval_ranking_selection(df, prob_col, universe_mask, budget=254, method_name="", setting_name=""):
    sub_df = df[universe_mask].copy()
    probs = sub_df[prob_col].values
    
    top_k_idx = np.argsort(probs)[::-1][:budget]
    sel_mask = np.zeros(len(sub_df), dtype=bool)
    sel_mask[top_k_idx] = True
    
    tp = int(sub_df[sel_mask]['is_gt'].sum())
    fp = int(sel_mask.sum() - tp)
    fn = int(126 - tp)
    count = int(sel_mask.sum())
    prec = tp / count if count > 0 else 0.0
    rec = tp / 126
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    
    row = {
        'Setting': setting_name,
        'Method': method_name,
        'Candidates': count,
        'TP': tp,
        'FP': fp,
        'FN': fn,
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'F1': round(f1, 4)
    }
    for s in curated_sessions:
        s_m = (sub_df['session'] == s)
        s_sel = sel_mask & s_m
        s_tp = int(sub_df[s_sel]['is_gt'].sum())
        s_cand = int(s_sel.sum())
        s_gt = int(df[(df['session'] == s)]['is_gt'].sum())
        s_prec = s_tp / s_cand if s_cand > 0 else 0.0
        s_rec = s_tp / s_gt if s_gt > 0 else 0.0
        s_f1 = 2 * s_prec * s_rec / (s_prec + s_rec) if (s_prec + s_rec) > 0 else 0.0
        row[f'{s}_TP'] = s_tp
        row[f'{s}_Cand'] = s_cand
        row[f'{s}_F1'] = round(s_f1, 4)
    return row

def run_classifier_mmr(df, prob_col, universe_mask, sim_mode="baseline", lambda_param=0.6, budget=254, setting_name="", method_name=""):
    sub_df = df[universe_mask].copy()
    all_scored = []
    
    # Pre-map records for similarity lookup
    recs_by_session = {}
    for r in sub_df.to_dict('records'):
        recs_by_session.setdefault(r['session'], {}).setdefault(r['group_id'], []).append(r)
        
    for s, grp_dict in recs_by_session.items():
        for gid, grp_recs in grp_dict.items():
            n = len(grp_recs)
            # Use out-of-fold predicted probability directly as relevance!
            rel_scores = [float(r[prob_col]) for r in grp_recs]
            
            # Similarity matrix
            sim_matrix = np.zeros((n, n))
            # Load cached vit if available
            vit_path = os.path.join(sessions_dir, s, "level2", "vit_embeddings.npz")
            vit_dict = dict(np.load(vit_path))
            
            for i in range(n):
                sim_matrix[i, i] = 1.0
                v_i = vit_dict.get(grp_recs[i]['filename'])
                for j in range(i + 1, n):
                    v_j = vit_dict.get(grp_recs[j]['filename'])
                    if v_i is not None and v_j is not None:
                        sim = float(np.clip(np.dot(v_i/(np.linalg.norm(v_i)+1e-9), v_j/(np.linalg.norm(v_j)+1e-9)), 0.0, 1.0))
                    else:
                        sim = 0.0
                    sim_matrix[i, j] = sim
                    sim_matrix[j, i] = sim
                    
            first_idx = int(np.argmax(rel_scores))
            selected_indices = [first_idx]
            order_and_scores = [(grp_recs[first_idx]['uid'], rel_scores[first_idx])]
            
            while len(selected_indices) < n:
                best_idx = None
                best_mmr = -999.0
                for i in range(n):
                    if i in selected_indices: continue
                    max_sim = max(sim_matrix[i, j] for j in selected_indices)
                    mmr_val = lambda_param * rel_scores[i] - (1.0 - lambda_param) * max_sim
                    if mmr_val > best_mmr:
                        best_mmr = mmr_val
                        best_idx = i
                selected_indices.append(best_idx)
                order_and_scores.append((grp_recs[best_idx]['uid'], best_mmr))
            all_scored.extend(order_and_scores)
            
    all_scored.sort(key=lambda x: x[1], reverse=True)
    top_k_uids = set(uid for uid, score in all_scored[:budget])
    
    tp = sum(1 for uid in top_k_uids if uid in all_gt)
    fp = len(top_k_uids) - tp
    fn = 126 - tp
    prec = tp / budget
    rec = tp / 126
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    
    row = {
        'Setting': setting_name,
        'Method': method_name,
        'Candidates': budget,
        'TP': tp,
        'FP': fp,
        'FN': fn,
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'F1': round(f1, 4)
    }
    for s in curated_sessions:
        s_sel = [u for u in top_k_uids if u.startswith(s + "/")]
        s_tp = sum(1 for u in s_sel if u in all_gt)
        s_cand = len(s_sel)
        s_gt = sum(1 for u in all_gt if u.startswith(s + "/"))
        s_prec = s_tp / s_cand if s_cand > 0 else 0.0
        s_rec = s_tp / s_gt if s_gt > 0 else 0.0
        s_f1 = 2 * s_prec * s_rec / (s_prec + s_rec) if (s_prec + s_rec) > 0 else 0.0
        row[f'{s}_TP'] = s_tp
        row[f'{s}_Cand'] = s_cand
        row[f'{s}_F1'] = round(s_f1, 4)
    return row

selection_rows = []

# Attach out-of-fold probabilities to df_all
for r_name, p_vals in oof_probs_by_rep.items():
    df_all[f'prob_{r_name}'] = p_vals

# 1. Setting A: Full Level 2 (1,264 frames)
l2_mask = np.ones(len(df_all), dtype=bool)

# Baseline E1 in Full L2
e1_uids = set(df_all[df_all['is_e1'] == 1]['uid'])
tp_e1 = len(e1_uids.intersection(all_gt))
prec_e1 = tp_e1 / 254
rec_e1 = tp_e1 / 126
f1_e1 = 2 * prec_e1 * rec_e1 / (prec_e1 + rec_e1)
row_e1 = {
    'Setting': 'Setting A (Full L2)',
    'Method': 'E1 Baseline (Production)',
    'Candidates': 254,
    'TP': tp_e1,
    'FP': 254 - tp_e1,
    'FN': 126 - tp_e1,
    'Precision': round(prec_e1, 4),
    'Recall': round(rec_e1, 4),
    'F1': round(f1_e1, 4)
}
for s in curated_sessions:
    s_sel = [u for u in e1_uids if u.startswith(s + "/")]
    s_tp = sum(1 for u in s_sel if u in all_gt)
    s_gt = sum(1 for u in all_gt if u.startswith(s + "/"))
    s_prec = s_tp / len(s_sel) if s_sel else 0.0
    s_rec = s_tp / s_gt if s_gt else 0.0
    s_f1 = 2 * s_prec * s_rec / (s_prec + s_rec) if (s_prec + s_rec) else 0.0
    row_e1[f'{s}_TP'] = s_tp
    row_e1[f'{s}_Cand'] = len(s_sel)
    row_e1[f'{s}_F1'] = round(s_f1, 4)
selection_rows.append(row_e1)

for r_name in feat_sets.keys():
    # Top-K Ranking
    row_rank = eval_ranking_selection(df_all, f'prob_{r_name}', l2_mask, budget=254, method_name=f'Top-254 Ranking ({r_name})', setting_name='Setting A (Full L2)')
    selection_rows.append(row_rank)
    # MMR with Classifier Relevance
    row_mmr = run_classifier_mmr(df_all, f'prob_{r_name}', l2_mask, lambda_param=0.6, budget=254, setting_name='Setting A (Full L2)', method_name=f'MMR with Classifier Rel ({r_name})')
    selection_rows.append(row_mmr)

# 2. Setting B: C3 Candidate Universe (529 candidates)
c3_mask = (df_all['is_c3'] == 1).values

# Baseline MMR (lambda=0.6) in C3
from experiment_mmr_diff import results as mmr_results
mmr_baseline_row = [r for r in mmr_results if r['method'] == 'Baseline (ViT Cosine Sim) [lambda=0.6]'][0]
row_mmr_base = {
    'Setting': 'Setting B (C3 Universe)',
    'Method': 'MMR Baseline (ViT Cosine, lambda=0.6)',
    'Candidates': 254,
    'TP': mmr_baseline_row['tp'],
    'FP': mmr_baseline_row['fp'],
    'FN': mmr_baseline_row['fn'],
    'Precision': round(mmr_baseline_row['prec'], 4),
    'Recall': round(mmr_baseline_row['rec'], 4),
    'F1': round(mmr_baseline_row['f1'], 4)
}
for s in curated_sessions:
    sm = mmr_baseline_row['per_session'][s]
    row_mmr_base[f'{s}_TP'] = sm['tp']
    row_mmr_base[f'{s}_Cand'] = sm['count']
    row_mmr_base[f'{s}_F1'] = round(sm['f1'], 4)
selection_rows.append(row_mmr_base)

for r_name in feat_sets.keys():
    # Top-K Ranking in C3
    row_rank = eval_ranking_selection(df_all, f'prob_{r_name}', c3_mask, budget=254, method_name=f'Top-254 Ranking ({r_name})', setting_name='Setting B (C3 Universe)')
    selection_rows.append(row_rank)
    # MMR with Classifier Relevance in C3
    row_mmr = run_classifier_mmr(df_all, f'prob_{r_name}', c3_mask, lambda_param=0.6, budget=254, setting_name='Setting B (C3 Universe)', method_name=f'MMR with Classifier Rel ({r_name})')
    selection_rows.append(row_mmr)

df_selection = pd.DataFrame(selection_rows)
out_sel_csv = os.path.join(scratch_dir, "sequence_relative_selection_results.csv")
df_selection.to_csv(out_sel_csv, index=False)
print(f"\nSelection results exported to {out_sel_csv}")

print("\n=== TOP RESULTS SUMMARY (BUDGET K=254) ===")
print(df_selection[['Setting', 'Method', 'Candidates', 'TP', 'Precision', 'Recall', 'F1']].to_string())
