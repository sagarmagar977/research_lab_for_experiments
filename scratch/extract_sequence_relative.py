import os
import sys
import json
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

proj_dir = r"f:\THESIS\prototype for thesis\candidate frame selction lab"
scratch_dir = r"C:\Users\S-A-G-A-R\.gemini\antigravity-ide\brain\a1ca5caf-a10f-4c08-9097-67719a8713ce\scratch"
sys.path.append(proj_dir)
sys.path.append(scratch_dir)

from modules.l2.keyframe_selector import get_spatial_cells_16x16, compute_vit_cosine_distance

sessions_dir = os.path.join(proj_dir, "sessions")
curated_sessions = [
    "slides_AA",
    "linear_algebra_session",
    "coding_test_frames_l1_curated",
    "CODING_SESSION",
    "MATH-SESSION",
    "math_test_frames",
    "matrix-sesson"
]

all_gt = set()
session_gt_map = {}
for s in curated_sessions:
    s_path = os.path.join(sessions_dir, s)
    gt_df = pd.read_csv(os.path.join(s_path, "level2", "l2_2_ground_truth.csv"))
    session_gt_map[s] = set(gt_df['frame_filename'])
    for fn in gt_df['frame_filename']:
        all_gt.add(f"{s}/{fn}")

records = []

for s in curated_sessions:
    s_path = os.path.join(sessions_dir, s)
    with open(os.path.join(s_path, "level2", "features_cache.json"), 'r', encoding='utf-8') as f:
        feat_data = json.load(f)
    with open(os.path.join(s_path, "level2", "grouping_runs.json"), 'r', encoding='utf-8') as f:
        groups = json.load(f).get("approach_a2", {}).get("groups", [])
    
    quality_map = {}
    q_path = os.path.join(s_path, "level2", "quality_cache.json")
    if os.path.exists(q_path):
        with open(q_path, 'r', encoding='utf-8') as f:
            q_data = json.load(f)
            for fn, q_info in q_data.get('frames', {}).items():
                quality_map[fn] = q_info.get('quality_score', 1.0)
                
    vit_path = os.path.join(s_path, "level2", "vit_embeddings.npz")
    vit_map = dict(np.load(vit_path))
    transitions = {t['frame_b']: t for t in feat_data.get('transitions', [])}
    
    for g in groups:
        gid = g.get('group_id', 1)
        g_frames_sorted = sorted(g.get("frames", []), key=lambda x: x['filename'])
        
        # Track group history causally
        cum_tokens = set()
        cum_cells = set()
        prev_tokens = set()
        prev_cells = set()
        prev_time = None
        prev_vec = None
        trailing_d_ssim = []
        trailing_ocr_loss = []
        
        max_tok_in_group = max(len(f.get('tokens', [])) for f in g_frames_sorted) if g_frames_sorted else 1
        
        for idx, f in enumerate(g_frames_sorted):
            fn = f['filename']
            uid = f"{s}/{fn}"
            is_gt = fn in session_gt_map[s]
            t_sec = float(f.get('timestamp_sec', 0.0))
            
            raw_toks = f.get('tokens', [])
            curr_tokens = set(t.lower() for t in raw_toks)
            curr_cells = get_spatial_cells_16x16(f.get('bboxes', []))
            curr_vec = vit_map.get(fn)
            q_score = quality_map.get(fn, f.get('quality_score', 1.0))
            
            t_feat = transitions.get(fn, {})
            curr_d_ssim = float(t_feat.get('d_ssim', 0.0) or 0.0)
            curr_ocr_loss = float(t_feat.get('ocr_loss', 0.0) or 0.0)
            
            mean_5_d = float(np.mean(trailing_d_ssim[-5:])) if trailing_d_ssim else 0.0
            std_5_d = float(np.std(trailing_d_ssim[-5:])) if trailing_d_ssim else 0.0
            mean_5_o = float(np.mean(trailing_ocr_loss[-5:])) if trailing_ocr_loss else 0.0
            std_5_o = float(np.std(trailing_ocr_loss[-5:])) if trailing_ocr_loss else 0.0
            z_d = (curr_d_ssim - mean_5_d) / std_5_d if std_5_d > 1e-6 else 0.0
            z_o = (curr_ocr_loss - mean_5_o) / std_5_o if std_5_o > 1e-6 else 0.0
            
            # --- Sequence-Relative Features (Causal) ---
            is_group_start = 1.0 if idx == 0 else 0.0
            
            if idx == 0:
                delta_tokens_added = len(curr_tokens)
                delta_tokens_removed = 0
                delta_tokens_net = len(curr_tokens)
                token_jaccard_dist_prev = 1.0
                spatial_cells_added = len(curr_cells)
                spatial_iou_dist_prev = 1.0
                vit_dist_prev = 1.0
                time_diff_prev = 0.0
            else:
                delta_tokens_added = len(curr_tokens - prev_tokens)
                delta_tokens_removed = len(prev_tokens - curr_tokens)
                delta_tokens_net = len(curr_tokens) - len(prev_tokens)
                
                # Jaccard distance
                union_t = len(curr_tokens.union(prev_tokens))
                token_jaccard_dist_prev = 1.0 - (len(curr_tokens.intersection(prev_tokens)) / union_t) if union_t > 0 else 0.0
                
                # Spatial IoU distance
                union_c = len(curr_cells.union(prev_cells))
                spatial_iou_dist_prev = 1.0 - (len(curr_cells.intersection(prev_cells)) / union_c) if union_c > 0 else 0.0
                
                # ViT cosine distance
                if curr_vec is not None and prev_vec is not None:
                    vit_dist_prev = compute_vit_cosine_distance(curr_vec, prev_vec)
                else:
                    vit_dist_prev = 0.0
                    
                time_diff_prev = t_sec - prev_time if prev_time is not None else 0.0
                
            # Cumulative group novelty (Causal: relative to preceding frames in group)
            cum_group_tokens_added = len(curr_tokens - cum_tokens)
            cum_group_cells_added = len(curr_cells - cum_cells)
            cum_group_token_novelty_ratio = (cum_group_tokens_added / max(1, len(curr_tokens))) if len(curr_tokens) > 0 else 0.0
            
            # Non-causal reference feature
            non_causal_token_ratio_to_group_max = len(curr_tokens) / max(1, max_tok_in_group)
            
            rec = {
                'uid': uid,
                'session': s,
                'group_id': gid,
                'filename': fn,
                'is_gt': int(is_gt),
                'timestamp_sec': t_sec,
                # Physical Scalars (Rep A)
                'token_count': len(raw_toks),
                'unique_token_count': len(curr_tokens),
                'spatial_cells_count': len(curr_cells),
                'quality_score': float(q_score),
                'd_ssim': curr_d_ssim,
                'ocr_loss': curr_ocr_loss,
                'mean_5_d_ssim': mean_5_d,
                'std_5_d_ssim': std_5_d,
                'mean_5_ocr_loss': mean_5_o,
                'std_5_ocr_loss': std_5_o,
                'z_d_ssim': z_d,
                'z_ocr_loss': z_o,
                # Sequence-Relative Features (Rep B)
                'is_group_start': is_group_start,
                'delta_tokens_added': float(delta_tokens_added),
                'delta_tokens_removed': float(delta_tokens_removed),
                'delta_tokens_net': float(delta_tokens_net),
                'token_jaccard_dist_prev': float(token_jaccard_dist_prev),
                'spatial_cells_added': float(spatial_cells_added),
                'spatial_iou_dist_prev': float(spatial_iou_dist_prev),
                'vit_dist_prev': float(vit_dist_prev),
                'time_diff_prev': float(time_diff_prev),
                'cum_group_tokens_added': float(cum_group_tokens_added),
                'cum_group_cells_added': float(cum_group_cells_added),
                'cum_group_token_novelty_ratio': float(cum_group_token_novelty_ratio),
                # Non-causal feature
                'non_causal_token_ratio_to_group_max': float(non_causal_token_ratio_to_group_max)
            }
            records.append(rec)
            
            cum_tokens.update(curr_tokens)
            cum_cells.update(curr_cells)
            prev_tokens = curr_tokens
            prev_cells = curr_cells
            prev_time = t_sec
            if curr_vec is not None: prev_vec = curr_vec
            trailing_d_ssim.append(curr_d_ssim)
            trailing_ocr_loss.append(curr_ocr_loss)

df_all = pd.DataFrame(records)
print(f"Total processed frames: {len(df_all)}")
print(f"Total GT: {df_all['is_gt'].sum()}")

# Export dataset
out_dataset = os.path.join(scratch_dir, "sequence_relative_features_dataset.csv")
df_all.to_csv(out_dataset, index=False)
print(f"Dataset saved to {out_dataset}")
