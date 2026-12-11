# Verified Thesis Evidence Ledger (`thesis_evidence.md`)

**Generated from local codebase, datasets, trained models, and evaluation outputs.**  
**Purpose:** Single verified source of truth for Google Docs thesis writing (`documentation/documentation_style.md`) and defense slides — every count, architecture, hyperparameter, and metric below is directly extracted from executed code and persisted artifacts.

---

## 1. Active System Architecture & Codebase Inventory

- **Pipeline:** `original_frames/` → **L1** (`candidate_frames/`) → **L2: State-Frame Selection** (`state_keyframe/`) → **L3: Final-Keyframe Selection** (`final_keyframe/`)
- **Design Constraints:** Crop-free, grouping-independent (no `grouping_runs.json` / `GroupingEngine` in active L2/L3), no ViT/CNN in active L2/L3.
- **Session Directory Layout (`sessions/<session>/`):**
  - `original_frames/`, `identical_frames/`, `candidate_frames/`, `state_keyframe/`, `final_keyframe/`, `annotations/` (`l2_2_ungrouped_ground_truth.csv`, `ungrouped_curation_meta.json`, `quality_cache.json`, `frame_cache_meta.json`, `frame_cache.npz`), `legacy/` (archived L2.1 grouping/ViT pilot files).
- **Key Implementation Files:**
  - Single-frame artifact cache: `modules/features/frame_cache.py` (`RapidOCR(det_limit_side_len=960, det_limit_type="max", use_cls=False)` + OpenCV stats + `64x36` grayscale/edge thumbnails).
  - Pairwise utilities: `modules/features/pairwise_utils.py`.
  - L2 Feature Extractor: `modules/features/l2_extractor.py` (`47` total features across `M0–M3`).
  - L3 Feature Extractor: `modules/features/l3_extractor.py` (`35` total features across `F0–F3`).
  - Dataset Exporter: `scripts/export_l2_l3_datasets.py`.
  - Phase 2 Ablation Runner: `scripts/run_phase2_ablations.py`.
  - Phase 3 Training & E2E Runner: `scripts/run_phase3_training.py`.
  - Live Inference & Session History UI: `modules/live_inference.py` + mode switcher (`🔬 Research Lab` ↔ `🎬 Live Inference`) in `app.py`.
- **Saved Production Models:**
  - `L2_models/l2_randomforest_combined.joblib` (`threshold = 0.22`, `47` features)
  - `L3_models/l3_randomforest_combined.joblib` (`threshold = 0.32`, `35` features)
- **Saved Plots & Reports:**
  - `reports/phase2_l2_ablation.csv`, `reports/phase2_l3_ablation.csv`
  - `reports/phase3_benchmarks.csv`, `reports/phase3_e2e_metrics.json`
  - `reports/plots/l2_evaluation.png`, `reports/plots/l3_evaluation.png`

---

## 2. Curated Dataset Counts (21 Fully Reviewed Sessions, Balanced 7 / 7 / 7)

*(Note: `research_problem_defination` had `0` frames / `NO_META` and was excluded from training and evaluation.)*

### 2.1 Domain-Level Summary & Ground-Truth Compression

| Domain | Sessions | Raw Frames (`original_frames/`) | L1 Candidates (`candidate_frames/`) | L2 States (`state_keyframe/`) | L3 Finals (`final_keyframe/`) | L2 Pos Rate (`L2/L1`) | L3 Pos Rate (`L3/L2`) | Total Reduction (`1 - L3/Raw`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Coding** | 7 | 4,470 | 1,774 | 554 | 266 | 31.2% | 48.0% | 94.0% |
| **Math** | 7 | 4,154 | 2,222 | 340 | 70 | 15.3% | 20.6% | 98.3% |
| **Slides** | 7 | 3,574 | 516 | 212 | 58 | 41.1% | 27.4% | 98.4% |
| **Combined** | **21** | **12,198** | **4,512** | **1,106** | **394** | **24.5%** | **35.6%** | **96.8%** |

### 2.2 Per-Session Breakdown

| Session | Domain | Raw | L1 Candidates | L2 States | L3 Finals |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `C-basic` | Coding | 637 | 219 | 117 | 66 |
| `CPP-class_objects_brocode` | Coding | 655 | 315 | 71 | 22 |
| `CPP_constructors_destructors` | Coding | 695 | 392 | 65 | 31 |
| `Java-basic-lesson` | Coding | 592 | 143 | 54 | 41 |
| `js-basic` | Coding | 656 | 235 | 129 | 70 |
| `Python-basic` | Coding | 630 | 334 | 68 | 15 |
| `python_oop` | Coding | 605 | 136 | 50 | 21 |
| `linear_algebra_session` | Math | 613 | 241 | 39 | 13 |
| `math - fator of polynomials` | Math | 715 | 481 | 79 | 11 |
| `Math-cylinder_tank` | Math | 311 | 158 | 26 | 10 |
| `math-derivation-using-limit` | Math | 436 | 125 | 26 | 6 |
| `math-instantenous_rate_of_change` | Math | 591 | 338 | 48 | 7 |
| `math_-_basic_of_fraction` | Math | 739 | 374 | 64 | 13 |
| `simultenious-equation` | Math | 749 | 505 | 58 | 10 |
| `primary_vs_seonday_data_in_research` | Slides | 642 | 50 | 23 | 4 |
| `research_defense_questions` | Slides | 527 | 168 | 24 | 13 |
| `research_definition` | Slides | 547 | 38 | 20 | 4 |
| `research_methodology` | Slides | 492 | 65 | 55 | 21 |
| `research_problem_vs_quesions` | Slides | 246 | 43 | 13 | 5 |
| `research_report_type` | Slides | 568 | 73 | 38 | 6 |
| `research_type` | Slides | 552 | 79 | 39 | 5 |

---

## 3. Feature Schema & Ablation Groups

- **L2 Features (`47` total, target = `state_frame` ∈ `{0, 1}`):**
  - `M0_temporal` (`8`): `is_session_start`, `is_session_end`, `rel_session_pos`, `prev_dt_sec`, `log_prev_dt`, `next_dt_sec`, `log_next_dt`, `dwell_ratio`
  - `M1_visual` (`8`): `log_laplacian_var`, `lap_vs_causal_mean`, `lap_causal_quantile`, `log_tenengrad_energy`, `edge_density`, `foreground_ink_ratio`, `brightness_mean`, `contrast_std`
  - `M2_ocr_layout` (`12`): `num_tokens`, `unique_tokens`, `token_dup_ratio`, `num_boxes`, `mean_conf`, `min_conf`, `std_conf`, `has_ocr`, `spatial_cells_count`, `spatial_coverage_frac`, `text_area_ratio`, `bbox_height_median`
  - `M3_transition_causal` (`11`): `prev_d_ssim`, `prev_pixel_mad`, `prev_edge_change`, `prev_d_ocr_jaccard`, `prev_d_layout_iou`, `prev_tokens_added`, `prev_tokens_removed`, `prev_tokens_net`, `ocr_jitter_prev_flag`, `trailing_5_mean_d_ssim`, `z_prev_d_ssim`
  - `M3_transition_offline` (`8`): `next_d_ssim`, `next_pixel_mad`, `next_edge_change`, `next_d_ocr_jaccard`, `next_d_layout_iou`, `next_tokens_added`, `next_tokens_removed`, `is_local_stability_valley`
- **L3 Features (`35` total, target = `final_frame` ∈ `{0, 1}`):**
  - `F0_quality` (`9`): `num_tokens`, `unique_tokens`, `num_boxes`, `mean_conf`, `spatial_cells_count`, `spatial_coverage_frac`, `edge_density`, `foreground_ink_ratio`, `log_laplacian_var`
  - `F1_local_state_trans` (`14`): `is_first_state`, `is_last_state`, `state_dt_prev`, `state_dt_next`, `prev_state_d_ssim`, `next_state_d_ssim`, `prev_state_ocr_jaccard_dist`, `next_state_ocr_jaccard_dist`, `prev_state_layout_iou_dist`, `next_state_layout_iou_dist`, `prev_state_ocr_preservation`, `prev_state_ocr_loss`, `next_state_ocr_preservation`, `next_state_ocr_loss`
  - `F2_cumulative_memory` (`8`): `novel_tokens_vs_session`, `novel_token_ratio_vs_session`, `novel_cells_vs_session`, `novel_cell_ratio_vs_session`, `max_prev_state_ocr_sim`, `max_prev_state_ssim`, `tokens_vs_running_max`, `rel_state_pos`
  - `F3_forward_erasure` (`4`): `max_fwd_ocr_containment`, `max_fwd_layout_containment`, `max_fwd_ssim`, `frames_remaining_in_states`

---

## 4. Models, Hyperparameters, & Validation Protocol

- **Cross-Validation (Zero Frame Leakage):**
  - **Combined:** 7-fold `StratifiedGroupKFold` grouped by `session_id`, stratified by `domain_type` (every fold holds out 1 unseen `Slides` + 1 unseen `Math` + 1 unseen `Coding` session).
  - **Domain-Specific:** 7-fold `LeaveOneGroupOut` (LOSO) per domain (`Slides`, `Math`, `Coding`).
  - **Threshold Tuning (Phase 3):** Nested inner 3-fold `GroupKFold` inside each outer training fold optimizing `F2-score` over `np.linspace(0.05, 0.85, 33)` to prevent in-sample tree overfitting.
- **Classical / Ensemble Models (`scikit-learn 1.9.1`, `xgboost 3.4.1`, `lightgbm 4.7.0`, median imputation):**
  - `RandomForest`: `n_estimators=300, class_weight="balanced", random_state=42`
  - `ExtraTrees`: `n_estimators=350, class_weight="balanced", random_state=42`
  - `XGBoost`: `n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=neg/pos, eval_metric="logloss"`
  - `LightGBM`: `n_estimators=250, learning_rate=0.05, num_leaves=31, class_weight="balanced"`
  - `DecisionTree`: `max_depth=6, class_weight="balanced"`
  - `LogisticRegression`: `StandardScaler` + `max_iter=1000, class_weight="balanced"`
- **Sequential Neural Models (`PyTorch 2.5.1+cu121`, CUDA):**
  - `GRU`, `BiGRU`, `LSTM`, `BiLSTM`: 1-layer recurrent network (`hidden_dim=64`, `bidirectional=False/True`) → `Dropout(0.2)` → `Linear(hidden_dim * (2 if bidir else 1), 1)`.
  - Preprocessing: fold-fit `SimpleImputer(median)` + `StandardScaler`, chronological session sequences `(1, seq_len, feat_dim)`.
  - Training: `AdamW(lr=1e-3, weight_decay=1e-4)`, `BCEWithLogitsLoss(pos_weight=neg/pos)`, `epochs=45`, `seed=42`.

---

## 5. Phase 2 Feature-Family Ablation Results (7-Fold `StratifiedGroupKFold`)

### 5.1 L2 Ablation (Best Model per Group from `reports/phase2_l2_ablation.csv`)

| Feature Group | # Feats | Best Model (by PR-AUC / F2) | F2 | F1 | Recall | Precision | PR-AUC | ROC-AUC |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0_temporal` | 8 | LogReg | 0.5932 | 0.4273 | 0.8002 | 0.2915 | 0.4915 | 0.7194 |
| `M0_M1_visual` | 16 | ExtraTrees | 0.6363 | 0.4393 | 0.9078 | 0.2898 | 0.4949 | 0.7298 |
| `M0_M1_M2_ocr` | 28 | ExtraTrees | 0.6390 | 0.4363 | 0.9259 | 0.2854 | 0.5433 | 0.7461 |
| `M0_M1_M2_M3_causal` | 34 | ExtraTrees | 0.6202 | 0.4137 | 0.9295 | 0.2660 | 0.4513 | 0.6649 |
| `M0_M1_M2_M3_offline` | 47 | ExtraTrees / LightGBM | **0.6657** | 0.4676 | 0.9277 | 0.3126 | **0.5789** *(LGBM)* / 0.5763 *(ET)* | **0.7761** |

*Key Finding:* Adding `t+1` settling lookahead (`M3_offline`) improves L2 `PR-AUC` by **`+0.1276`** (`0.4513 → 0.5789`) and `ROC-AUC` by **`+0.1112`** (`0.6649 → 0.7761`) over strictly causal features.

### 5.2 L3 Ablation (Best Model per Group from `reports/phase2_l3_ablation.csv`)

| Feature Group | # Feats | Best Model | F2 | F1 | Recall | Precision | PR-AUC | ROC-AUC |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `F0_quality` | 9 | ExtraTrees | 0.7347 | 0.5474 | 0.9518 | 0.3842 | 0.5404 | 0.6803 |
| `F0_F1_local_trans` | 23 | LogReg / ExtraTrees | 0.8270 | 0.7576 | 0.8807 | 0.6648 | **0.8756** *(ET)* | 0.9017 *(ET)* |
| `F0_F1_F2_cumulative` | 31 | LogReg | **0.8429** | 0.7712 | 0.8985 | 0.6756 | 0.8434 | 0.9039 |
| `F0_F1_F2_F3_all` | 35 | LogReg / XGBoost / ET | 0.8345 *(LR)* | **0.8105** *(XGB)* | 0.8858 *(LR)* | **0.7966** *(XGB)* | 0.8730 *(ET)* | **0.9072** *(ET)* |

*Key Finding:* State-to-state transition & erasure features (`F1`) produce a **`+0.3352` PR-AUC** jump (`0.5404 → 0.8756`) over single-frame quality alone (`F0`).

---

## 6. Phase 3 Model Comparison (`reports/phase3_benchmarks.csv`)

### 6.1 Combined L2 Benchmark (7-Fold `StratifiedGroupKFold`, `N = 4,512`, `Pos = 1,106`)

| Model | F2 | F1 | Recall | Precision | Specificity | PR-AUC | ROC-AUC | TP / FP / FN / TN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **RandomForest** | **0.6828** | **0.5168** | 0.8689 | 0.3678 | 0.5150 | **0.5808** | **0.7860** | 961 / 1652 / 145 / 1754 |
| ExtraTrees | 0.6737 | 0.4956 | 0.8861 | 0.3440 | 0.4513 | 0.5789 | 0.7778 | 980 / 1869 / 126 / 1537 |
| XGBoost | 0.6537 | 0.4514 | **0.9322** | 0.2978 | 0.2863 | 0.5738 | 0.7695 | 1031 / 2431 / 75 / 975 |
| LightGBM | 0.6517 | 0.4563 | 0.9123 | 0.3042 | 0.3224 | 0.5789 | 0.7675 | 1009 / 2308 / 97 / 1098 |
| LogisticRegression | 0.6268 | 0.4324 | 0.8951 | 0.2851 | 0.2710 | 0.5179 | 0.7346 | 990 / 2483 / 116 / 923 |
| DecisionTree | 0.6091 | 0.4244 | 0.8580 | 0.2819 | 0.2904 | 0.4348 | 0.6896 | 949 / 2417 / 157 / 989 |
| GRU | 0.5957 | 0.4844 | 0.7034 | 0.3694 | 0.6101 | 0.4984 | 0.7231 | 778 / 1328 / 328 / 2078 |
| LSTM | 0.5765 | 0.4838 | 0.6609 | 0.3815 | 0.6521 | 0.4956 | 0.7240 | 731 / 1185 / 375 / 2221 |
| BiGRU | 0.5652 | 0.4878 | 0.6320 | 0.3972 | 0.6885 | 0.4911 | 0.7225 | 699 / 1061 / 407 / 2345 |
| BiLSTM | 0.5501 | 0.4933 | 0.5958 | **0.4208** | **0.7337** | 0.5025 | 0.7355 | 659 / 907 / 447 / 2499 |

### 6.2 Combined Oracle L3 Benchmark (7-Fold `StratifiedGroupKFold`, `N = 1,106`, `Pos = 394`)

| Model | F2 | F1 | Recall | Precision | Specificity | PR-AUC | ROC-AUC | TP / FP / FN / TN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **RandomForest** | **0.8412** | **0.8105** | 0.8629 | 0.7640 | 0.8525 | 0.8662 | 0.9037 | 340 / 105 / 54 / 607 |
| ExtraTrees | 0.8406 | 0.7900 | 0.8782 | 0.7178 | 0.8090 | **0.8736** | **0.9071** | 346 / 136 / 48 / 576 |
| XGBoost | 0.8221 | 0.7675 | 0.8629 | 0.6911 | 0.7865 | 0.8687 | 0.8994 | 340 / 152 / 54 / 560 |
| LightGBM | 0.8214 | 0.7914 | 0.8426 | 0.7461 | 0.8413 | 0.8706 | 0.8981 | 332 / 113 / 62 / 599 |
| LogisticRegression | 0.8150 | 0.7303 | **0.8832** | 0.6225 | 0.7037 | 0.8430 | 0.9027 | 348 / 211 / 46 / 501 |
| LSTM | 0.7914 | 0.7690 | 0.8071 | 0.7344 | 0.8385 | 0.8402 | 0.8889 | 318 / 115 / 76 / 597 |
| GRU | 0.7910 | 0.7681 | 0.8071 | 0.7327 | 0.8371 | 0.8354 | 0.8931 | 318 / 116 / 76 / 596 |
| BiLSTM | 0.7741 | 0.7819 | 0.7690 | **0.7953** | **0.8904** | 0.8392 | 0.8872 | 303 / 78 / 91 / 634 |
| BiGRU | 0.7612 | 0.7647 | 0.7589 | 0.7706 | 0.8750 | 0.8234 | 0.8863 | 299 / 89 / 95 / 623 |
| DecisionTree | 0.7455 | 0.7229 | 0.7614 | 0.6881 | 0.8090 | 0.6989 | 0.7898 | 300 / 136 / 94 / 576 |

### 6.3 Domain-Specific Best Models (7-Fold LOSO per Domain)

| Level | Domain | Best Model (by F2) | F2 | F1 | Recall | Precision | Specificity | PR-AUC | ROC-AUC |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **L2** | Slides | LightGBM *(BiGRU F1=0.8074)* | **0.8639** | 0.7765 | 0.9340 | 0.6644 | 0.6711 | 0.8540 | 0.9091 |
| **L2** | Math | ExtraTrees | **0.5533** | 0.3764 | 0.8059 | 0.2455 | 0.5526 | 0.4115 | 0.7600 |
| **L2** | Coding | XGBoost *(LGBM F1=0.5002)* | **0.6978** | 0.4913 | 0.9693 | 0.3290 | 0.1025 | 0.5127 | 0.6709 |
| **L3** | Slides | **LSTM** | **0.9760** | **0.9661** | **0.9828** | **0.9500** | **0.9805** | **0.9860** | **0.9914** |
| **L3** | Math | **BiGRU** | **0.6484** | **0.6569** | 0.6429 | 0.6716 | 0.9185 | 0.6493 | **0.8654** |
| **L3** | Coding | **LightGBM** *(BiLSTM F1=0.8165, ET PR-AUC=0.9070)* | **0.8501** | 0.7953 | 0.8910 | 0.7182 | 0.6771 | 0.8711 | 0.8692 |

*Key Domain Insight:* On domain-specific L3, sequential neural models **outperform all classical models** on both **Slides** (`LSTM`: `F2 = 0.9760`, `F1 = 0.9661`, `57/58` finals recovered) and **Math** (`BiGRU`: `F2 = 0.6484`, `F1 = 0.6569`, `ROC-AUC = 0.8654` vs. RandomForest `F2 = 0.5068`, `F1 = 0.3846`), demonstrating that bidirectional temporal context is critical for mathematical derivation erasure/completion.

---

## 7. End-to-End Pipeline Evaluation (`reports/phase3_e2e_metrics.json`)

**Pipeline:** `L1 Candidates (4,512)` → `L2 [RandomForest, OOF] (2,613 predicted states)` → `L3 [RandomForest, OOF] (893 predicted finals)` evaluated against `394` ground-truth final keyframes:

- **F2:** `0.5387` | **F1:** `0.4134` | **Recall:** `0.6751` (`266 / 394`) | **Precision:** `0.2979` | **Specificity:** `0.8477`
- **PR-AUC:** `0.4587` | **ROC-AUC:** `0.8411`
- **Confusion Matrix:** `TP = 266`, `FP = 627`, `FN = 128`, `TN = 3,491`
- **Frame Reduction:** `80.2%` reduction from L1 candidates (`4,512 → 893`), `92.7%` reduction from Raw frames (`12,198 → 893`).
- **Cascading Error Propagation Evidence:** Comparing Oracle L3 (`F2 = 0.8412`, `F1 = 0.8105`, `PR-AUC = 0.8662`) vs. End-to-End (`F2 = 0.5387`, `F1 = 0.4134`, `PR-AUC = 0.4587`) directly quantifies downstream error propagation from L2 false negatives (`145 FN`) and false positives (`1,652 FP`), empirically motivating recall-weighted L2 optimization and the Human-in-the-Loop (HITL) review stage.

