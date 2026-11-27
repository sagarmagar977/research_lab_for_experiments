# Supervised L2.2 Pilot — Learning Capacity & Sequence-Context Study (`XGBoost`, `GRU`, `LSTM`)

Isolated experiment testing whether small frame-level and recurrent models can fit the human Level 2.2 keyframe annotations on the frozen 7-session A2 universe (`1,264` frames, `62` groups, `126` ground-truth keyframes), and evaluating unseen-session generalization via Leave-One-Session-Out (LOSO) cross-validation.

- **Isolation Guarantee:** Zero modifications to L1, L2.1 (`grouping_runs.json`), frozen L2.2 (`modules/l2/keyframe_selector.py` Modes `A–E2` and `F`), ground-truth CSVs, or existing `scratch/` outputs (`git status --short` verified zero modified tracked files).
- **Experiment Workspace:** All pilot scripts, checkpoints, training curves, and predictions are stored exclusively under [`scratch/l2_supervised_pilot/`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot).
- **Hardware & Runtime:** `NVIDIA GeForce RTX 2060 with Max-Q Design` (`torch 2.5.1+cu121`, `xgboost 3.4.1`, `sklearn 1.9.1`), total end-to-end runtime `884.58s`.

---

## 1. Dataset & Annotation Verification

Verified directly via [`inspect_data.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/inspect_data.py) and [`build_features.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/build_features.py):

| Session | Domain | Frames (`fc` / `A2`) | A2 Groups | GT Total | `final` | `state` | Non-KF (`0`) | Chrono & Alignment |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `slides_AA` | `Slides` | 225 | 33 | 33 | 33 | 0 | 192 | `100%` verified |
| `linear_algebra_session` | `LinAlg_Matrix` | 34 | 5 | 19 | 12 | 7 | 15 | `100%` verified |
| `matrix-sesson` | `LinAlg_Matrix` | 42 | 2 | 5 | 2 | 3 | 37 | `100%` verified |
| `MATH-SESSION` | `Math` | 505 | 8 | 35 | 9 | 26 | 470 | `100%` verified |
| `math_test_frames` | `Math` | 80 | 2 | 5 | 2 | 3 | 75 | `100%` verified |
| `CODING_SESSION` | `Coding` | 334 | 11 | 25 | 12 | 13 | 309 | `100%` verified |
| `coding_test_frames_l1_curated` | `Coding` | 44 | 1 | 4 | 0 | 4 | 40 | `100%` verified |
| **Total** | **4 Domains** | **1,264** | **62** | **126** | **70** | **56** | **1,138** | **0 errors** |

- **Integrity & Alignment Checks:**
  - `0` missing mappings between GT CSV rows, `features_cache.json`, `approach_a2` groups (`gid_mis = 0`), `vit_embeddings.npz` (`768-d`, all `L2-norm = 1.0000`, `0` NaN/Inf), and `quality_cache.json`.
  - `0` intra-session duplicates and `0` cross-session `(session, filename)` duplicates (`319` filenames collide if keyed by basename alone, so all pipelines key by `session/filename`).
  - `100%` chronological ordering verified across `candidate_seq_idx`, frame `timestamp_sec`, intra-group frames, and group boundaries (`1,257` consecutive transitions present, `0` gaps).
- **Missing Value & Normalization Findings:**
  - `38` of `1,257` transitions (`35` in `MATH-SESSION`, `3` in `matrix-sesson`) have `ocr_preservation = None` and `ocr_loss = None` when `frame_a` has `0` OCR tokens (`ocr_valid_raw = False`). `19` frames (`17` `MATH-SESSION`, `2` `matrix-sesson`) have empty `confidences`. Handled explicitly via zero-imputation paired with binary validity flags (`prev_ocr_valid`, `next_ocr_valid`, `has_ocr`).
  - `features_cache.json` scalar metrics (`d_ssim`, `d_ocr_jaccard`, `d_layout_iou`, `d_vit_cosine`, `ocr_preservation`, `ocr_loss`, `layout_preservation`, `layout_loss`) lie in `[0, 1]`, while token/box counts (`0–108`), `delta_time_sec` (`1–77s`), and `laplacian_variance` are unnormalized. Note `quality_cache.json` (`quality_score` in `[0.20, 1.00]`) uses session-wide `P5`/`P95` quantiles, so it is excluded from strictly causal inputs and restricted to the offline track.
- **Preserved Ground-Truth Annotation Anomalies (`12 / 62` groups, unmodified):**
  - **Multi-`final` groups (`4`):** `linear_algebra_session` G3 (`4 final + 3 state`, length 11, finals at `[0, 3, 7, 10]`), `linear_algebra_session` G4 (`5 final + 3 state`, length 17, finals at `[4, 5, 6, 13, 16]`), `MATH-SESSION` G6 (`2 final + 11 state`, length 124, finals at `[85, 123]`), `CODING_SESSION` G8 (`2 final + 1 state`, length 49, finals at `[12, 45]`).
  - **Zero-`final` group (`1`):** `coding_test_frames_l1_curated` G1 (`0 final + 4 state`, length 44).
  - **Non-terminal single-`final` groups (`7` in `CODING_SESSION`):** G1 (`33/36`), G2 (`31/33`), G4 (`16/20`), G5 (`42/44`), G6 (`23/26`), G9 (`19/21`), G11 (`45/47`) place the `final` label 1–4 frames before the end of the group (plus G8 at `[12, 45]/49`).

---

## 2. Feature Engineering, Causality Distinction & Leakage Prevention

All identifiers (`filename`, `session`, `domain`, `group_id`, `candidate_seq_idx`, `original_frame_id`, `timestamp_sec`, `img_w`, `img_h` resolution fingerprints, and GT roles) were strictly excluded from model inputs. Four nested feature sets were evaluated ([`feature_meta.json`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/feature_meta.json)):

1. **`CausalCompact` (`46` dims — Strictly Causal `0..t`, Zero Future Lookahead):**
   - *Frame instantaneous (`11` dims):* `num_tokens`, `unique_tokens`, `token_dup_ratio`, `num_boxes`, `spatial_cells_count`, `spatial_coverage_frac`, `mean_conf`, `min_conf`, `std_conf`, `has_ocr`, `log_laplacian_var`.
   - *Causal sharpness context (`2` dims):* `lap_vs_causal_mean`, `lap_causal_quantile` (computed strictly over frames `0..t` seen so far in the session).
   - *Preceding transition `t-1 -> t` (`19` dims):* `is_session_start`, `prev_dt_sec`, `log_prev_dt`, `prev_d_ssim`, `prev_d_ocr_jaccard`, `prev_d_layout_iou`, `prev_d_vit_cosine`, `prev_ocr_preservation`, `prev_ocr_loss`, `prev_ocr_valid`, `prev_layout_preservation`, `prev_layout_loss`, `prev_layout_valid`, `prev_tokens_added`, `prev_tokens_removed`, `prev_tokens_net`, `prev_cells_added`, `prev_cells_removed`, `ocr_jitter_prev_flag` (`prev_d_ssim < 0.01 & prev_ocr_loss >= 0.20 & prev_ocr_valid`).
   - *Causal intra-group history `0..pos` (`14` dims):* `is_group_start`, `causal_pos_idx`, `causal_elapsed_sec`, `log_causal_elapsed`, `cum_tokens_added`, `cum_token_novelty_ratio`, `cum_cells_added`, `cum_cell_novelty_ratio`, `tokens_vs_causal_group_max`, `vit_dist_from_group_start`, `vit_min_dist_prev_in_group`, `trailing_5_mean_d_ssim`, `z_prev_d_ssim`, `z_prev_ocr_loss`.
2. **`CausalPlusViT16` (`62` dims):** `CausalCompact` + top `16` ViT PCA components (`90.57%` full-set variance; fit strictly per training fold).
3. **`OfflineCompact` (`72` dims — EXPLICIT OFFLINE-ONLY):** Adds `26` retrospective/within-group features available after L2.1 finishes a group:
   - *Next-frame lookahead (`14` dims):* `has_next_in_session`, `has_next_in_group`, `next_dt_sec` (dwell duration `dt_next`), `log_next_dt`, `dwell_ratio_next_vs_prev`, `next_d_ssim`, `next_d_ocr_jaccard`, `next_d_layout_iou`, `next_d_vit_cosine`, `next_ocr_preservation`, `next_ocr_loss`, `next_ocr_valid`, `next_tokens_added`, `next_tokens_removed`.
   - *Group-complete lookahead (`12` dims):* `is_last_in_group`, `rel_pos_in_group`, `frames_remaining_in_group`, `group_len_offline`, `tokens_vs_group_max_offline`, `cells_vs_group_max_offline`, `max_fwd_ocr_pres_in_group`, `mean_fwd_ocr_pres_in_group`, `ocr_loss_to_group_last`, `vit_sim_to_last_in_group`, `vit_min_dist_fwd_in_group`, `quality_score_cached`.
4. **`OfflinePlusViT16` (`88` dims — EXPLICIT OFFLINE-ONLY):** `OfflineCompact` + fold-fit `16`-d ViT PCA.

- **Scaling & Leak Prevention:** `StandardScaler` (and `PCA(16)` where enabled) was fit exclusively on training data (`all 1,264 frames` for In-Sample; `sessions != held_out` for each of the 7 LOSO folds). Notice also that running a **Bidirectional** GRU/LSTM over `CausalCompact` (`CausalCompact_BiDir`) is explicitly tagged **OFFLINE-ONLY (Sequence-End Context)** because the backward pass reads future group frames `t+1..L-1`.

---

## 3. Model Architectures, Parameter Counts & Training Configurations

Implemented in [`run_pilot.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/run_pilot.py):

- **Model 1 — XGBoost (`xgb.XGBClassifier`):** `n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, min_child_weight=2, reg_lambda=1.0`.
  - Task A (Binary): `scale_pos_weight = n_neg / n_pos` (`9.0317` full dataset).
  - Task B (3-Class): `multi:softprob` (`num_class=3`) with `compute_sample_weight('balanced')`.
- **Models 2 & 3 — `SeqKeyframeRNN` (`GRU` / `LSTM`):** `Linear(D, 32) -> LayerNorm(32) -> GELU -> Dropout -> 1-layer GRU/LSTM(32, 32) -> Dropout -> Linear(32 or 64, C)`.
  - Sequences grouped strictly per A2 group (`62` sequences, `T_max = 124`), processed via `pack_padded_sequence` + `pad_packed_sequence` so padded positions neither advance recurrent states (crucial for reverse pass initialization) nor enter loss computation (`mask > 0.5`).
  - Task A Loss: `BCEWithLogitsLoss(pos_weight = n_neg / n_pos)`. Task B Loss: `CrossEntropyLoss(weight = N / (3 * class_count))`.
  - Optimizer: `AdamW(lr=3e-3)`, `CosineAnnealingLR(eta_min=1e-4)`, `grad_clip=1.0`, full-batch sequence updates (`seed=42`).
    - *In-Sample Regime:* `250` epochs, `weight_decay=1e-4`, `dropout=0.15`.
    - *LOSO Regime:* `120` epochs, `weight_decay=5e-4`, `dropout=0.20` (fixed stopping, zero test-session checkpoint selection).

| Architecture | Direction | Binary Params (`CausalCompact` / `OfflineCompact`) | Binary Params (`+ViT16`) | 3-Class Params (`CausalCompact` / `OfflineCompact`) |
| :--- | :--- | :---: | :---: | :---: |
| `XGBoost` | Frame | 150 trees (`max_depth=3`) | 150 trees (`max_depth=3`) | 150×3 trees (`max_depth=3`) |
| `GRU` | `UniDir(Causal)` | `7,937` / — | `8,449` | `8,003` / — |
| `LSTM` | `UniDir(Causal)` | `10,049` / — | `10,561` | `10,115` / — |
| `GRU` | `BiDir(OfflineSeq)` | `14,305` / `15,137` | `—` / `15,649` | `14,435` / `15,267` |
| `LSTM` | `BiDir(OfflineSeq)` | `18,529` / `19,361` | `—` / `19,873` | `18,659` / `19,491` |

---

## 4. Training Curves (In-Sample Learning Dynamics)

Sampled checkpoints saved under `scratch/l2_supervised_pilot/curves/`:

| Epoch | `GRU_Uni_Causal` (Loss / F1 / K) | `LSTM_Uni_Causal` (Loss / F1 / K) | `GRU_Bi_Causal` (Loss / F1 / K) | `GRU_Uni_Causal+ViT16` (Loss / F1 / K) | `GRU_Bi_Offline` (Loss / F1 / K) | `LSTM_Bi_Offline` (Loss / F1 / K) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1.259 / 0.204 / 698 | 1.255 / 0.195 / 837 | 1.241 / 0.352 / 266 | 1.275 / 0.185 / 1234 | 1.273 / 0.268 / 397 | 1.260 / 0.230 / 751 |
| **25** | 0.859 / 0.429 / 322 | 0.869 / 0.436 / 314 | 0.682 / 0.562 / 244 | 0.745 / 0.486 / 298 | 0.481 / 0.620 / 242 | 0.524 / 0.615 / 235 |
| **50** | 0.572 / 0.548 / 305 | 0.616 / 0.527 / 314 | 0.359 / 0.733 / 204 | 0.469 / 0.602 / 286 | 0.249 / 0.776 / 196 | 0.231 / 0.784 / 193 |
| **75** | 0.428 / 0.705 / 220 | 0.473 / 0.638 / 241 | 0.199 / 0.843 / 173 | 0.282 / 0.775 / 194 | 0.134 / 0.881 / 160 | 0.119 / 0.894 / 156 |
| **100** | 0.335 / 0.737 / 216 | 0.400 / 0.639 / 253 | 0.136 / 0.881 / 160 | 0.236 / 0.748 / 211 | 0.081 / 0.900 / 154 | 0.082 / 0.930 / 145 |
| **150** | 0.217 / 0.834 / 176 | 0.288 / 0.733 / 215 | 0.073 / 0.966 / 135 | 0.150 / 0.866 / 165 | 0.030 / 0.992 / 128 | 0.033 / 0.977 / 132 |
| **200** | 0.169 / 0.832 / 177 | 0.260 / 0.746 / 212 | 0.054 / 0.977 / 132 | 0.116 / 0.916 / 149 | 0.025 / 0.996 / 127 | 0.024 / 0.992 / 128 |
| **250** | **0.202 / 0.837 / 175** | **0.281 / 0.759 / 206** | **0.042 / 0.984 / 130** | **0.129 / 0.923 / 147** | **0.024 / 1.000 / 126** | **0.021 / 1.000 / 126** |

All three GRU/LSTM sequence configurations reach `Recall = 1.0000` (`Final_Rec = 1.00, State_Rec = 1.00`) by epoch 100–125; the remaining 125 epochs systematically prune false positives down to exact `K = 126` in offline/bidirectional modes (`BiGRU Causal` drops from `160 -> 130`; `BiGRU Offline` and `BiLSTM Offline` converge cleanly to `K = 126, F1 = 1.0000`).

---

## 5. Primary Experiment — In-Sample Learning Capacity (`N = 1,264`, GT = `126`)

### 5A. Task A — Binary Keyframe Selection (`p >= 0.5`, Actual GT = `126`)

| Model | Features | Regime | `Pred_K` | `TP / FP / FN / TN` | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | `Final_Rec` | `State_Rec` | `Grp_Exact` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `XGBoost` | `CausalCompact` | Causal | 186 | `125 / 61 / 1 / 1077` | 0.9509 | 0.6720 | 0.9921 | 0.8013 | 0.9924 | 0.9270 | 1.0000 | 0.9821 | 36/62 |
| `GRU` | `CausalCompact` | Causal | 175 | `126 / 49 / 0 / 1089` | 0.9612 | 0.7200 | **1.0000** | **0.8372** | 0.9984 | 0.9773 | 1.0000 | 1.0000 | 32/62 |
| `LSTM` | `CausalCompact` | Causal | 206 | `126 / 80 / 0 / 1058` | 0.9367 | 0.6117 | 1.0000 | 0.7590 | 0.9946 | 0.9230 | 1.0000 | 1.0000 | 30/62 |
| `XGBoost` | `CausalPlusViT16` | Causal | 199 | `124 / 75 / 2 / 1063` | 0.9391 | 0.6231 | 0.9841 | 0.7631 | 0.9915 | 0.9252 | 1.0000 | 0.9643 | 33/62 |
| `GRU` | `CausalPlusViT16` | Causal | 147 | `126 / 21 / 0 / 1117` | 0.9834 | 0.8571 | **1.0000** | **0.9231** | 0.9987 | 0.9827 | 1.0000 | 1.0000 | 48/62 |
| `LSTM` | `CausalPlusViT16` | Causal | 186 | `126 / 60 / 0 / 1078` | 0.9525 | 0.6774 | 1.0000 | 0.8077 | 0.9974 | 0.9623 | 1.0000 | 1.0000 | 38/62 |
| `GRU` | `CausalCompact` | Offline (`BiDir`) | 130 | `126 / 4 / 0 / 1134` | 0.9968 | 0.9692 | **1.0000** | **0.9844** | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 58/62 |
| `LSTM` | `CausalCompact` | Offline (`BiDir`) | 144 | `126 / 18 / 0 / 1120` | 0.9858 | 0.8750 | 1.0000 | 0.9333 | 0.9993 | 0.9896 | 1.0000 | 1.0000 | 48/62 |
| `XGBoost` | `OfflineCompact` | Offline | 149 | `126 / 23 / 0 / 1115` | 0.9818 | 0.8456 | 1.0000 | 0.9164 | 0.9995 | 0.9947 | 1.0000 | 1.0000 | 48/62 |
| **`GRU`** | **`OfflineCompact`** | **Offline (`BiDir`)** | **126** | **`126 / 0 / 0 / 1138`** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **62/62** |
| **`LSTM`** | **`OfflineCompact`** | **Offline (`BiDir`)** | **126** | **`126 / 0 / 0 / 1138`** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **62/62** |
| `XGBoost` | `OfflinePlusViT16` | Offline | 144 | `126 / 18 / 0 / 1120` | 0.9858 | 0.8750 | 1.0000 | 0.9333 | 0.9995 | 0.9956 | 1.0000 | 1.0000 | 52/62 |
| `GRU` | `OfflinePlusViT16` | Offline (`BiDir`) | 126 | `126 / 0 / 0 / 1138` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 62/62 |
| `LSTM` | `OfflinePlusViT16` | Offline (`BiDir`) | 126 | `126 / 0 / 0 / 1138` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 62/62 |

### 5B. Task B — Three-Class Prediction (`0: Non-KF`, `1: state`, `2: final`; `argmax`)

| Model | Features | Regime | Acc (`3-cls`) | Macro F1 | `State` (`P / R / F1`) | `Final` (`P / R / F1`) | Pred Counts (`S / F`) | 3×3 CM `[[Bg->0,1,2], [St->0,1,2], [Fin->0,1,2]]` | `BinProj` F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `XGBoost` | `CausalCompact` | Causal | 0.9438 | 0.8411 | 0.583 / 1.000 / 0.737 | 0.693 / 1.000 / 0.819 | `96 / 101` | `[[1067,40,31],[0,56,0],[0,0,70]]` | 0.7802 |
| `GRU` | `CausalCompact` | Causal (`Uni`) | 0.8821 | 0.7369 | 0.344 / 1.000 / 0.511 | 0.625 / 1.000 / 0.769 | `163 / 112` | `[[989,107,42],[0,56,0],[0,0,70]]` | 0.6284 |
| `LSTM` | `CausalCompact` | Causal (`Uni`) | 0.8608 | 0.7044 | 0.318 / 1.000 / 0.483 | 0.556 / 1.000 / 0.714 | `176 / 126` | `[[962,120,56],[0,56,0],[0,0,70]]` | 0.5888 |
| `GRU` | `CausalPlusViT16` | Causal (`Uni`) | 0.9502 | 0.8557 | 0.622 / 1.000 / 0.767 | 0.707 / 1.000 / 0.828 | `90 / 99` | `[[1075,34,29],[0,56,0],[0,0,70]]` | 0.8000 |
| `GRU` | `CausalCompact` | Offline (`BiDir`) | 0.9691 | 0.9034 | 0.718 / 1.000 / 0.836 | 0.805 / 1.000 / 0.892 | `78 / 87` | `[[1099,22,17],[0,56,0],[0,0,70]]` | 0.8660 |
| `LSTM` | `CausalCompact` | Offline (`BiDir`) | 0.9565 | 0.8721 | 0.577 / 1.000 / 0.732 | 0.833 / 1.000 / 0.909 | `97 / 84` | `[[1083,41,14],[0,56,0],[0,0,70]]` | 0.8208 |
| `XGBoost` | `OfflineCompact` | Offline | 0.9771 | 0.9250 | 0.727 / 1.000 / 0.842 | 0.897 / 1.000 / 0.946 | `77 / 78` | `[[1109,21,8],[0,56,0],[0,0,70]]` | 0.8968 |
| `GRU` | `OfflineCompact` | Offline (`BiDir`) | 0.9834 | 0.9449 | 0.836 / 1.000 / 0.911 | 0.875 / 1.000 / 0.933 | `67 / 80` | `[[1117,11,10],[0,56,0],[0,0,70]]` | 0.9231 |
| `LSTM` | `OfflineCompact` | Offline (`BiDir`) | 0.9786 | 0.9315 | 0.824 / 1.000 / 0.903 | 0.824 / 1.000 / 0.903 | `68 / 85` | `[[1111,12,15],[0,56,0],[0,0,70]]` | 0.9032 |
| **`GRU`** | **`OfflinePlusViT16`** | **Offline (`BiDir`)** | **0.9984** | **0.9944** | **0.983 / 1.000 / 0.991** | **0.986 / 1.000 / 0.993** | **`57 / 71`** | **`[[1136,1,1],[0,56,0],[0,0,70]]`** | **0.9921** |
| `LSTM` | `OfflinePlusViT16` | Offline (`BiDir`) | 0.9889 | 0.9642 | 0.933 / 1.000 / 0.966 | 0.875 / 1.000 / 0.933 | `60 / 80` | `[[1124,4,10],[0,56,0],[0,0,70]]` | 0.9474 |

- **Key In-Sample Takeaways:**
  1. Zero confusion between `state` (`56/56`) and `final` (`70/70`) occurs in **any** 3-class model once fit in-sample (`CM[1,2] == 0` and `CM[2,1] == 0` across all 14 rows); all remaining errors are background-vs-keyframe false positives, which vanish almost completely (`1` state FP, `1` final FP out of `1,138` background frames) under `BiGRU` + `OfflinePlusViT16`.
  2. Sequence learning clearly helps even in-sample: `BiGRU CausalCompact` solves **all `62/62` groups** cleanly except 4 coding background frames (`Slides F1 = 1.000, LinAlg F1 = 1.000, Math F1 = 1.000, Coding F1 = 0.9355`), outperforming frame-level `XGBoost CausalCompact` (`F1 0.9844 vs 0.8013`, `Grp_Exact 58 vs 36`), and `BiGRU/BiLSTM OfflineCompact` learn **all 62 groups (`62/62` exact, all 4 domains `F1 = 1.0000`)**, including the 12 anomalous multi-final / zero-final / penultimate-coding groups.

---

## 6. Per-Domain & Per-Session Breakdown (Thresholded `p >= 0.5` Binary)

From [`per_session_results.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/per_session_results.csv):

- **In-Sample Learning Coverage Across Domains (Binary F1 @ `p >= 0.5`):**
  - `GRU Uni CausalCompact`: `Slides 0.8919` (`41/33`), `LinAlg_Matrix 0.8000` (`36/24`), `Math 0.8247` (`57/40`), `Coding 0.8286` (`41/29`) — hits at least 1 GT in `62/62` groups (`Grp_HitAny=62/62`).
  - `GRU Bi CausalCompact`: `Slides 1.0000`, `LinAlg_Matrix 1.0000`, `Math 1.0000`, `Coding 0.9355` (`4` FPs all in `CODING_SESSION`, `Grp_Exact=58/62`).
  - `GRU Bi OfflineCompact` & `LSTM Bi OfflineCompact`: **`1.0000` across ALL 7 sessions and ALL 4 domains** (`62/62 Grp_Exact`).
- **LOSO Unseen-Session Domain Breakdown (`LOSO BiGRU OfflineCompact` @ `p >= 0.5`):**
  - `slides_AA`: `Pred_K=61, TP=33/33` (`P=0.5410, R=1.0000, F1=0.7021, ROC=0.9817, PR=0.8584`)
  - `linear_algebra_session`: `Pred_K=13, TP=13/19` (`P=1.0000, R=0.6842, F1=0.8125, ROC=0.9825, PR=0.9868`)
  - `matrix-sesson`: `Pred_K=15, TP=4/5` (`P=0.2667, R=0.8000, F1=0.4000, ROC=0.8757, PR=0.4181`)
  - `MATH-SESSION`: `Pred_K=15, TP=12/35` (`P=0.8000, R=0.3429, F1=0.4800, ROC=0.7898, PR=0.4539`; `Final_Rec=1.0000`, `State_Rec=0.1154`)
  - `math_test_frames`: `Pred_K=3, TP=3/5` (`P=1.0000, R=0.6000, F1=0.7500, ROC=0.9867, PR=0.9000`; `Final_Rec=1.0000`, `State_Rec=0.3333`)
  - `CODING_SESSION`: `Pred_K=33, TP=5/25` (`P=0.1515, R=0.2000, F1=0.1724, ROC=0.7170, PR=0.1548`; `Final_Rec=0.4167`, `State_Rec=0.0000`)
  - `coding_test_frames_l1_curated`: `Pred_K=9, TP=1/4` (`P=0.1111, R=0.2500, F1=0.1538, ROC=0.7187, PR=0.1748`; `State_Rec=0.2500`)

---

## 7. Representative Successful & Failed Predictions

Inspected directly via [`analyze_examples.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/analyze_examples.py) from [`frame_predictions.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/frame_predictions.csv):

| Case Type | Frame UID (Group, Pos/Len, Time) | Role | Snippet / Context | `XGB Causal` (In / LOSO) | `GRU Uni Causal` (In / LOSO) | `GRU Bi Causal` (In / LOSO) | `GRU Bi Offline` (In / LOSO) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Math Intermediate `state`** | `MATH-SESSION/frame_0029.jpg` (`G1, 17/42, 00:29`) | `state` | `x-49 0 x x x` (`next_dt=1s`) | `0.915 / 0.392` | `0.999 / 0.094` | `0.999 / 0.306` | `1.000 / 0.062` |
| **Math Intermediate `state` (LOSO Hit)** | `MATH-SESSION/frame_0042.jpg` (`G1, 26/42, 00:42`) | `state` | `x-49 0 q t-x q x` (`next_dt=4s`) | `0.838 / 0.471` | `0.991 / 0.959` | `0.993 / 0.641` | `0.998 / 0.876` |
| **Completed Eqn (`final`)** | `linear_algebra_session/frame_0058.jpg` (`G2, 3/4, 00:58`) | `final` | `linear equations... a2 anxn` (`next_dt=13s`) | `0.697 / 0.122` | `0.954 / 0.014` | `0.993 / 0.188` | `0.999 / 0.992` |
| **Multi-final Anchor (`final`)** | `linear_algebra_session/frame_0071.jpg` (`G3, 0/11, 01:11`) | `final` | `examples this is a linear...` (`next_dt=24s`) | `0.856 / 0.249` | `0.931 / 0.238` | `0.998 / 0.949` | `0.999 / 0.109` |
| **Coding `state` Milestone** | `CODING_SESSION/frame_0078.jpg` (`G1, 22/36, 01:18`) | `state` | `item banana item apple...` (`56 tok`) | `0.768 / 0.433` | `0.996 / 0.348` | `0.996 / 0.101` | `0.998 / 0.002` |
| **Coding `final` Milestone** | `CODING_SESSION/frame_0196.jpg` (`G3, 37/38, 03:16`) | `final` | `...print 10 in` (`50 tok, next_dt=2s`) | `0.725 / 0.667` | `0.989 / 0.235` | `0.987 / 0.984` | `0.978 / 0.994` |
| **Slide Animation FP Suppressed by BiDir** | `slides_AA/frame_0320.png` (`G14, 5/7, 05:20`) | `none` | `what is the f1 score...` (`cum_add=19`) | `0.870 / 0.270` | **`0.997`** / `0.041` | **`0.056`** / `0.055` | **`0.002`** / `0.127` |
| **LinAlg Pre-Final FP Suppressed by Offline** | `linear_algebra_session/frame_0442.jpg` (`G4, 8/17, 07:22`) | `none` | `for example 3 8 4 is not a solution...` | `0.817 / 0.757` | `0.941 / 0.959` | `0.058 / 0.937` | `0.031 / 0.020` |
| **Coding Penultimate Final Miss (LOSO)** | `CODING_SESSION/frame_0296.jpg` (`G5, 42/44, 04:56`) | `final` | `age 10 ishappy true...` (`pos 42/44`) | `0.724 / 0.137` | `0.913 / 0.004` | `0.957 / 0.003` | `0.994 / 0.004` |
| **Coding Trailing Group-End FP (LOSO)** | `CODING_SESSION/frame_0433.jpg` (`G8, 48/49, 07:13`) | `none` | `while true user_input...` (`pos 48/49`) | `0.555 / 0.624` | `0.011 / 0.216` | `0.139 / 0.959` | `0.108 / 0.997` |

- **Behavioral Insights:**
  1. Backward context directly cures progressive buildup false positives: `slides_AA/frame_0320.png` (`Uni-GRU 0.997 -> BiGRU 0.056`) and `linear_algebra_session/frame_0442.jpg` (`Uni-GRU 0.941 -> BiGRU 0.058`).
  2. In `CODING_SESSION`, because human `final` annotations frequently occur 1–4 frames before the end of the group (`frame_0296` at `42/44`), LOSO `Offline Bi-GRU` learns the "pick the last frame" prior from Slides/Math (`frame_0433` `pos 48/49 -> 0.997` FP; `frame_0297` `pos 43/44 -> 0.996` FP) and misses the human-annotated penultimate milestone (`frame_0296 -> 0.004` FN).

---

## 8. Secondary Experiment — Leave-One-Session-Out (LOSO) Generalization

Reported separately from In-Sample learning capacity ([`loso_binary_results.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/loso_binary_results.csv), [`loso_3cls_results.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/loso_3cls_results.csv)):

### 8A. LOSO Thresholded Binary (`p >= 0.5`, Uncalibrated Balanced Weights)

| Model | Features | Regime | `Pred_K` | `TP / FP / FN / TN` | Prec | Rec | F1 | ROC-AUC | PR-AUC | `Final_Rec` | `State_Rec` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `XGBoost` | `CausalCompact` | Causal | 448 | `57 / 391 / 69 / 747` | 0.1272 | 0.4524 | 0.1986 | 0.5794 | 0.1242 | 0.4571 | 0.4464 |
| `GRU` | `CausalCompact` | Causal (`Uni`) | 384 | `48 / 336 / 78 / 802` | 0.1250 | 0.3810 | 0.1882 | 0.5629 | 0.1904 | 0.3286 | 0.4464 |
| `LSTM` | `CausalCompact` | Causal (`Uni`) | 579 | `58 / 521 / 68 / 617` | 0.1002 | 0.4603 | 0.1645 | 0.5262 | 0.1485 | 0.3143 | 0.6429 |
| `XGBoost` | `CausalPlusViT16` | Causal | 571 | `82 / 489 / 44 / 649` | 0.1436 | 0.6508 | 0.2353 | 0.6115 | 0.1255 | 0.7571 | 0.5179 |
| `GRU` | `CausalPlusViT16` | Causal (`Uni`) | 667 | `85 / 582 / 41 / 556` | 0.1274 | 0.6746 | 0.2144 | 0.5925 | 0.1306 | 0.7429 | 0.5893 |
| `GRU` | `CausalCompact` | Offline (`BiDir`) | 103 | `51 / 52 / 75 / 1086` | **0.4951** | 0.4048 | 0.4454 | 0.8077 | 0.4540 | 0.4571 | **0.3393** |
| `LSTM` | `CausalCompact` | Offline (`BiDir`) | 114 | `49 / 65 / 77 / 1073` | 0.4298 | 0.3889 | 0.4083 | 0.7858 | 0.3772 | 0.5571 | 0.1786 |
| `XGBoost` | `OfflineCompact` | Offline | 176 | `71 / 105 / 55 / 1033` | 0.4034 | 0.5635 | 0.4702 | **0.8397** | 0.4405 | 0.8429 | 0.2143 |
| `GRU` | `OfflineCompact` | Offline (`BiDir`) | 149 | `71 / 78 / 55 / 1060` | 0.4765 | 0.5635 | 0.5164 | 0.8318 | 0.4362 | 0.8429 | 0.2143 |
| `LSTM` | `OfflineCompact` | Offline (`BiDir`) | 151 | `70 / 81 / 56 / 1057` | 0.4636 | 0.5556 | 0.5054 | 0.8378 | **0.4667** | 0.8429 | 0.1964 |
| `LSTM` | `OfflinePlusViT16` | Offline (`BiDir`) | 160 | `76 / 84 / 50 / 1054` | 0.4750 | **0.6032** | **0.5315** | 0.8312 | 0.3923 | **0.8714** | 0.2679 |

### 8B. LOSO Three-Class (`argmax`)

- `XGBoost CausalCompact`: `Acc=0.6511, MacroF1=0.3206` (`State F1=0.0966`, `Final F1=0.0730`).
- `GRU CausalCompact (UniDir)`: `Acc=0.5142, MacroF1=0.2817` (`State F1=0.0923`, `Final F1=0.0713`).
- `GRU CausalCompact_BiDir`: `Acc=0.8703, MacroF1=0.4868` (`State F1=0.1143`, `Final F1=0.4074`).
- `LSTM CausalCompact_BiDir`: `Acc=0.8750, MacroF1=0.5407` (`State F1=0.1280`, `Final F1=0.5588`).
- `XGBoost OfflineCompact`: `Acc=0.8790, MacroF1=0.5896` (`State F1=0.0602`, `Final F1=0.7746`).
- `GRU OfflineCompact`: `Acc=0.8908, MacroF1=0.6152` (`State F1=0.1374`, `Final F1=0.7660`, `BinProj F1=0.5221`).
- **`GRU OfflinePlusViT16`**: `Acc=0.9011, MacroF1=0.6161` (`State F1=0.1391`, `Final F1=0.7606`, `BinProj F1=0.5447`, `CM=[[1077,45,16],[46,8,2],[10,6,54]]`).
- **Interpretation:** Under unseen-session LOSO, `final` detection generalizes cleanly once sequence-end/offline context is provided (`Final F1 = 0.76–0.77`, `Final_Rec = 0.84–0.94`), whereas unseen `state` detection collapses (`State F1 = 0.13–0.16`) because `56` total `state` frames split across heterogeneous domains lack shared low-level signatures across unseen videos.

---

## 9. Fair Comparison with Frozen L2.2 (`A–E2`, `F`) & Budget Conversion

To compare fairly without conflating thresholded counts with fixed-budget selection:
- **Frozen L2.2 (`KeyframeSelectorL2_2`)** has a natural group-stopping count (`K = 249–380`, with `Mode D` & `Mode E1` at `K = 254`).
- **Supervised budget conversion (`K = 126` and `K = 254`)**: Frames across all `1,264` candidates are globally ranked in descending order of continuous score — `P(keyframe)` for Task A binary, or `P(state) + P(final) = 1 - P(bg)` for Task B 3-class — and the top `K` frames are selected.

| Source / Regime | Method | Score / Rule | `K` | `TP` | `Prec` | `Rec` | `F1` | `Final_Rec` | `State_Rec` | `Slides F1` | `LinAlg F1` | `Math F1` | `Coding F1` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Frozen L2.2** | `Mode A` | Heuristic | 291 | 64 | 0.2199 | 0.5079 | 0.3070 | 0.7143 | 0.2500 | 0.6214 | 0.5614 | 0.1630 | 0.0820 |
| **Frozen L2.2** | `Mode B` | Heuristic | 267 | 66 | 0.2472 | 0.5238 | 0.3359 | 0.7429 | 0.2500 | 0.6875 | 0.5517 | 0.2051 | 0.0820 |
| **Frozen L2.2** | `Mode C` | Heuristic | 249 | 63 | 0.2530 | 0.5000 | 0.3360 | 0.7286 | 0.2143 | **0.7253** | 0.5517 | 0.1579 | 0.0893 |
| **Frozen L2.2** | `Mode D` | Heuristic | 254 | 65 | 0.2559 | 0.5159 | 0.3421 | 0.8000 | 0.1607 | 0.7174 | 0.5333 | 0.2105 | 0.0702 |
| **Frozen L2.2** | **`Mode E1` (Prod)** | Heuristic | 254 | 66 | 0.2598 | 0.5238 | **0.3474** | 0.8000 | 0.1786 | 0.7174 | 0.5333 | 0.2281 | 0.0702 |
| **Frozen L2.2** | `Mode E2` | Heuristic | 255 | 66 | 0.2588 | 0.5238 | 0.3465 | 0.8000 | 0.1786 | 0.7174 | 0.5333 | 0.2261 | 0.0702 |
| **Frozen L2.2** | `Mode F` | Heuristic | 380 | 67 | 0.1763 | 0.5317 | 0.2648 | 0.7143 | 0.3036 | 0.4853 | 0.4225 | 0.1216 | 0.1325 |
| **InSample (Budget)** | `GRU Uni Causal` | Bin Top-K | 126 | 121 | 0.9603 | 0.9603 | 0.9603 | 0.9429 | 0.9821 | 0.9412 | 0.9362 | 0.9877 | 0.9643 |
| **InSample (Budget)** | `GRU Bi Causal` | Bin Top-K | 126 | **126** | **1.0000** | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **InSample (Budget)** | `GRU / LSTM Bi Offline` | Bin Top-K | 126 | **126** | **1.0000** | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **LOSO (Causal)** | `XGB CausalCompact` | Bin Top-K | 126 | 16 | 0.1270 | 0.1270 | 0.1270 | 0.1143 | 0.1429 | 0.0625 | 0.2667 | 0.1552 | 0.0476 |
| **LOSO (Causal)** | `GRU Uni CausalCompact` | Bin Top-K | 126 | 25 | 0.1984 | 0.1984 | 0.1984 | 0.1571 | 0.2500 | 0.1250 | 0.5946 | 0.1527 | 0.0556 |
| **LOSO (Causal)** | `GRU Uni Causal+ViT16` | Bin Top-K | 126 | 15 | 0.1190 | 0.1190 | 0.1190 | 0.1143 | 0.1250 | 0.0000 | 0.1481 | 0.1600 | 0.0500 |
| **LOSO (OfflineSeq)** | `GRU Bi CausalCompact` | Bin Top-K | 126 | 59 | 0.4683 | 0.4683 | 0.4683 | 0.5429 | **0.3750** | 0.5614 | 0.6909 | **0.5135** | 0.1515 |
| **LOSO (OfflineSeq)** | `GRU Bi CausalCompact` | Bin Top-K | 254 | 84 | 0.3307 | 0.6667 | 0.4421 | 0.7857 | **0.5179** | **0.7317** | 0.7458 | 0.3356 | 0.1556 |
| **LOSO (Offline)** | `XGB OfflineCompact` | Bin Top-K | 126 | 58 | 0.4603 | 0.4603 | 0.4603 | 0.7571 | 0.0893 | 0.6392 | 0.6667 | 0.4528 | 0.0635 |
| **LOSO (Offline)** | `XGB OfflineCompact` | Bin Top-K | 254 | 77 | 0.3031 | 0.6111 | 0.4053 | 0.8714 | 0.2857 | 0.4889 | 0.7143 | 0.4545 | 0.1463 |
| **LOSO (Offline)** | `GRU Bi OfflineCompact` | Bin Top-K | 126 | 67 | 0.5317 | 0.5317 | 0.5317 | 0.8143 | 0.1786 | **0.7765** | 0.6122 | 0.4912 | 0.1639 |
| **LOSO (Offline)** | `GRU Bi OfflineCompact` | **3Cls Top-K** | 126 | **70** | **0.5556** | **0.5556** | **0.5556** | 0.8429 | 0.1964 | **0.7765** | 0.7547 | 0.4444 | 0.1667 |
| **LOSO (Offline)** | `GRU Bi OfflineCompact` | Bin Top-K | 254 | 85 | 0.3346 | 0.6746 | 0.4474 | 0.9000 | 0.3929 | 0.4925 | 0.7273 | 0.4571 | 0.2182 |
| **LOSO (Offline)** | **`LSTM Bi Offline+ViT16`** | **3Cls Top-K** | **254** | **90** | **0.3543** | **0.7143** | **0.4737** | **0.9429** | **0.4286** | 0.6667 | 0.6575 | **0.5000** | **0.2286** |

- **Budget-Matched Findings vs Frozen E1 (`K = 254, TP = 66, F1 = 0.3474`):**
  - Strictly **causal** LOSO ranking performs poorly (`F1 = 0.1270–0.1984` at `K=126`, `0.1368–0.1842` at `K=254`), proving causal online prediction without lookahead is currently inferior to E1.
  - Adding **group-complete context** immediately reverses the comparison: even **`LOSO BiGRU CausalCompact`** (ZERO hand-crafted offline features, only bidirectional sequence context) reaches **`F1 = 0.4683` at `K=126` and `TP = 84/126` (`F1 = 0.4421`, `State_Rec = 0.5179` vs E1 `0.1786`) at `K=254`**.
  - At `K=126` (half E1's frame budget), **`LOSO BiGRU OfflineCompact` (3-class score)** achieves **`TP = 70/126, F1 = 0.5556`** (`+4 TP` more than E1 in half the budget). At exact **`K=254`**, **`LOSO BiLSTM Offline+ViT16` (3-class score)** achieves **`TP = 90/126, Recall = 0.7143, F1 = 0.4737`** (`+24 TP`, `+19.0%` absolute recall, `+0.1263 F1` over E1), improving **every domain except Slides (`0.6667` vs `0.7174`)**, including doubling/tripling Math (`0.5000` vs `0.2281`) and Coding (`0.2286` vs `0.0702`).

---

## 10. Verdict: Can Supervised Models Learn Human Annotations & What Are They Learning?

1. **Can they fit the training annotations?** **Yes — completely.** Small recurrent models (`~15K` parameters) reach `F1 = 1.0000` (`126/126 TP`, `0 FP`, `62/62` exact groups) on `OfflineCompact`, `F1 = 0.9844` on `BiGRU CausalCompact`, and `Macro-F1 = 0.9944` on 3-class `BiGRU Offline+ViT16`. Thus, current feature caches already contain sufficient signal to represent both `state` and `final` decisions, and learning capacity is **not** blocked by optimization or architecture size.
2. **What appears to be driving the models?**
   - *XGBoost Top-5 Causal Importances ([`run_summary.json`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/run_summary.json)):* `prev_d_ssim` (`0.0745`), `prev_dt_sec` (`0.0478`), `log_prev_dt` (`0.0466`), `lap_vs_causal_mean` (`0.0401`), `spatial_cells_count` (`0.0347`).
   - *XGBoost Top-5 Offline Importances:* `next_d_vit_cosine` (`0.0568`), `prev_cells_removed` (`0.0530`), `has_next_in_group` (`0.0490`), `log_next_dt` (`0.0477`), `next_dt_sec` (`0.0369`), followed by `rel_pos_in_group` (`0.0365`) and `vit_sim_to_last_in_group` (`0.0359`).
   - Notice the sharp gap between **`Uni-GRU` (`F1 = 0.8372` in-sample / `ROC = 0.5629` LOSO)** and **`Bi-GRU` (`F1 = 0.9844` in-sample / `ROC = 0.8077` LOSO)** on identical causal features: recurrent lookahead (`t+1..L-1`) is the primary structural mechanism distinguishing progressive buildup frames (`none` / `state`) from settled terminal anchors (`final`).
   - Adding `ViT_PCA16` improves in-sample causal fitting (`Uni-GRU F1 0.8372 -> 0.9231`) but **hurts causal LOSO ranking** (`K=126 F1 0.1984 -> 0.1190`) because raw visual principal axes encourage session-appearance memorization on only `6` training videos.

---

## 11. Limitations & Recommended Next Experiment

- **Key Limitations Observed:**
  1. **Severe Sample Bottleneck for Unseen Generalization (`7` sessions / `62` groups):** The huge gap between In-Sample (`F1 = 1.000`) and LOSO (`F1 = 0.516–0.556`, especially `Coding F1 = 0.16–0.23` and `State F1 = 0.14–0.16`) is a **generalization/data diversity gap**, not an in-sample learning failure. `CODING_SESSION` contains frequent small IDE token edits where penultimate `final` labels (`1–4` frames before group end) contradict the group-end prior learned from Slides/Math.
  2. **Threshold Calibration Drift Under `pos_weight`:** Weighted `CausalCompact` LOSO triggers `384–729` raw positives at `p >= 0.5` unless budgeted (`K=126/254`) or calibrated.
  3. **Fixed Causal vs Offline Boundary:** Strict real-time L2.2 (`0` lookahead) underperforms heuristic E1 in LOSO (`K=254 F1 = 0.184` vs `0.347`), confirming that L2.2 should operate **group-wise offline after L2.1 finishes a group** (matching how [`keyframe_selector.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/modules/l2/keyframe_selector.py) already operates) or with at least a short future lookahead buffer.
- **Recommended Next Experiment (Before Production Integration):**
  1. **Expand Annotated Dataset First:** Curate and annotate at least **8–12 additional sessions weighted toward Coding (`4+` sessions) and Handwritten Math (`4+` sessions)**, explicitly verifying whether penultimate coding `final` labels represent deliberate semantic completion or annotator convention differences.
  2. **Domain-Invariant Group-Relative Modeling (`BiGRU` 3-class + Per-Group Soft Budget):** Keep frozen L2.2 intact, test `BiGRU` on compact structural + within-group normalized features (dropping high-variance `ViT_PCA` session coordinates or restricting to pairwise ViT cosine distances, plus comparing per-group top-`m` selection / minimum-1-per-group decoding vs global Top-K) once the expanded Coding/Math sessions are added.

