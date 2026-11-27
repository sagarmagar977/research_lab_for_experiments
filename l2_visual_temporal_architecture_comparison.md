# Level 2.2 Visual & Visual-Temporal Architecture Comparison (`CNN`, `ViT`, `ViT + GRU`, `ViT + LSTM`, `CNN + GRU`, `CNN + LSTM`)

Isolated experimental extension of the L2 supervised keyframe selection pilot evaluating six visual and visual-temporal deep learning architectures (`12` frozen + partially fine-tuned variants) against the existing tabular/sequence baselines (`XGBoost`, `GRU`, `LSTM`) and Frozen L2.2 (`Mode E1`) using identical 7-fold Leave-One-Session-Out (LOSO) splits and `K = 126` / `K = 254` budgets.

- **Bottom-Line Conclusion (Before Details):** None of the 12 pure-visual or visual-RNN models reaches the unseen-session accuracy or ranking quality of engineered-feature `BiGRU`/`BiLSTM` (`OfflineCompact` LOSO `Macro_F1 = 0.6152`, `K126_F1 = 0.5556`, `K254_F1 = 0.4737`), and **none surpasses Frozen L2.2 `Mode E1` (`K=254, F1=0.3474`)**. Best pure-visual `Macro_F1` is `0.3730` (`ViT + GRU Frozen`), best `K=126 F1` is `0.3254` (`CNN + GRU Frozen`), and best `K=254 F1` is `0.2895` (`CNN + LSTM Frozen`). However, **visual + RNN hybrids strongly outperform standalone image classifiers AND strictly causal feature-only unidirectional `GRU`/`LSTM`**, showing that temporal sequence context rescues much of the spatial signal while raw `224x224` frames alone lack explicit transition magnitudes (`d_ssim`, `ocr_loss`) and dwell duration (`next_dt_sec`).
- **Isolation & Safety Verified:** Zero modifications to L1, L2.1 (`grouping_runs.json`), frozen L2.2 (`modules/l2/keyframe_selector.py` Modes `A–E2`, `F`), ground-truth CSVs, or existing `XGBoost`/`GRU`/`LSTM` checkpoints (`scratch/l2_supervised_pilot/checkpoints/`).

---

## 1. Initial Audit & Critical Engineering Findings

Full pre-implementation audit documented in [`visual_pilot_audit.md`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/visual_pilot_audit.md) via [`audit_visual_infra.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/audit_visual_infra.py):

- **Dataset & Image Verification:** Exact 7-session `approach_a2` partition from [`pilot_dataset.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/pilot_dataset.csv): `1,264` candidate frames across `62` chronological groups (`126` positives: `70 final`, `56 state`, `1,138 background`). `0` missing images across all `1,264` labeled frames (`CODING_SESSION` `334`, `MATH-SESSION` `505`, `coding_test_frames_l1_curated` `44`, `linear_algebra_session` `34`, `math_test_frames` `80`, `matrix-sesson` `42`, `slides_AA` `225`) plus `725` unseen test frames (`98` groups) in `streamlit-session`.
- **Critical HF ViT Pooler Bug Caught:** Default HuggingFace `ViTModel.from_pretrained("google/vit-base-patch16-224")` (`add_pooling_layer=True`) reports `pooler.dense.weight` and `pooler.dense.bias` as **`MISSING` (randomly initialized)** because ImageNet ViT weights include `classifier.*` rather than a tanh pooler. Note that [`modules/l2/feature_extractor.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/modules/l2/feature_extractor.py#L177) uses `pooler_output`. All new ViT architectures set `add_pooling_layer=False` and read **`outputs.last_hidden_state[:, 0]`** (`768-d` pretrained CLS token directly). Additionally, in `transformers 5.17.0`, `ViTModel` submodules are named `embeddings`, `layers`, and `layernorm` (not `.encoder.layer`).
- **Pretrained Cache Reuse & VRAM Budgeting:** Reused locally cached `google/vit-base-patch16-224` (`model.safetensors`, `346.3 MB`) and `torchvision` `ResNet18_Weights.IMAGENET1K_V1` (`resnet18-f37072fd.pth`, `44.7 MB`) with `local_files_only=True`. Only trainable heads, RNNs, and unfrozen top blocks are serialized in `*_ui.pt`. On `NVIDIA GeForce RTX 2060 with Max-Q Design` (`6.44 GB` VRAM), maximum A2 group length reaches `T_max = 124` (`MATH-SESSION` G6), requiring chunked encoding and AMP mixed precision (`float16`).

---

## 2. Architecture Designs & Pretrained Backbones

Implemented in [`visual_common.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/visual_common.py) and loaded in [`modules/l2_supervised_pilot_lab.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/modules/l2_supervised_pilot_lab.py). All inputs are actual RGB frame images resized to `224x224` (`Image.Resampling.BILINEAR`).

| Arch | Backbone (`Pretrained ID`) | Backbone Out | Partial-FT Scope | Temporal Head | Classifier Head | Total Params | Trainable Params (`Frozen` / `Partial-FT`) |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: | :---: |
| **A. CNN** | `ResNet-18` (`IMAGENET1K_V1`) | `512-d` avgpool | `layer4` (lower BNs frozen in `eval()`) | None (single frame) | `LN(512) -> Do(0.3) -> Linear(512,128) -> GELU -> Do(0.21) -> Linear(128,3)` | `11,243,587` | `67,075` / `8,460,803` |
| **B. ViT** | `ViT-B/16` (`google/vit-base-patch16-224`) | `768-d` CLS (`[:,0]`) | `layers.11` + `layernorm` | None (single frame) | `LN(768) -> Do(0.3) -> Linear(768,128) -> GELU -> Do(0.21) -> Linear(128,3)` | `85,899,011` | `100,355` / `7,189,763` |
| **C. ViT + GRU** | `ViT-B/16` (`add_pooling_layer=False`) | `768-d` seq | `layers.11` + `layernorm` | `Proj(768->64) -> BiGRU(h=32, 1L)` | `Do(0.175) -> Linear(64, 3)` | `85,868,547` | `69,891` / `7,159,299` |
| **D. ViT + LSTM** | `ViT-B/16` (`add_pooling_layer=False`) | `768-d` seq | `layers.11` + `layernorm` | `Proj(768->64) -> BiLSTM(h=32, 1L)` | `Do(0.175) -> Linear(64, 3)` | `85,874,819` | `76,163` / `7,165,571` |
| **E. CNN + GRU** | `ResNet-18` (`IMAGENET1K_V1`) | `512-d` seq | `layer4` | `Proj(512->64) -> BiGRU(h=32, 1L)` | `Do(0.175) -> Linear(64, 3)` | `11,229,507` | `52,995` / `8,446,723` |
| **F. CNN + LSTM** | `ResNet-18` (`IMAGENET1K_V1`) | `512-d` seq | `layer4` | `Proj(512->64) -> BiLSTM(h=32, 1L)` | `Do(0.175) -> Linear(64, 3)` | `11,235,779` | `59,267` / `8,452,995` |

- **Exact Sequence Boundaries:** Hybrid models C–F form one sequence per A2 group (`62` sequences total, max length `124`) strictly sorted by `pos_in_group`, packed via `pack_padded_sequence(..., enforce_sorted=False)` and masked on padded steps (`Proj`: `LayerNorm(d_in) -> Dropout(0.25) -> Linear(d_in, 64) -> LayerNorm(64) -> GELU -> Dropout(0.175)`). Both forward and backward hidden states operate strictly inside L2.1 group boundaries (matching L2.2 offline group-level design).
- **Pretrained Normalization:** ResNet-18 uses ImageNet `mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)`; ViT-B/16 uses `mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)`.

---

## 3. Training Configurations, Low-Power Split Equivalence & LOSO Methodology

- **Loss & Imbalance Handling:** Three-class `CrossEntropyLoss(weight=w, label_smoothing=0.05)` with inverse-frequency balanced class weights `w_c = N_tr / (3 * count_c)` computed dynamically per fold (`seed=42`).
- **Conservative Non-Flipping Augmentation:** Random resized crop (`scale in [0.93, 1.0]`, bilinear resize to `224x224`) + mild brightness (`[0.92, 1.08]` sequence-consistent / `[0.90, 1.10]` frame) and contrast jitter. Horizontal/vertical flips strictly disabled (text/equations/code orientation must remain intact).
- **Optimizer & Schedules:**
  - `AdamW` (`weight_decay=1e-2`) + `CosineAnnealingLR(eta_min=1e-5)` + `grad_clip=1.0`, AMP `float16` mixed precision.
  - Learning rates: standalone head `1e-3`; hybrid `proj + BiRNN + head` `1.5e-3`; fine-tuned `ResNet layer4` `5e-5`; fine-tuned `ViT layers.11 + layernorm` `2e-5`.
  - Early stopping score: `val_macro_f1 + 0.5 * val_roc_bin - 0.05 * val_loss` (`patience=7 / max_epochs=25` for raw CNN scripts [`train_standalone.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/train_standalone.py); `patience=6 / max_epochs=20` for cooled runs [`train_visual_cool.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/train_visual_cool.py); min stopping epoch `6`). Full-7-session `*_ui.pt` models train for `max(6, median_best_epoch)` without test leakage.
- **Exact Split Caching for Thermal Safety (`RTX 2060 Max-Q`):** Because `ViT layers[0..10]` and `ResNet conv1..layer3` are frozen with zero dropout (lower BNs kept in `eval()`), running them once via [`prepare_cool_cache.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/prepare_cool_cache.py) across clean + augmented views (`4` views for frozen features, `3` views for pre-split partial-FT tensors `h10`/`h3`) reduced peak GPU heat below `62°C` while matching full end-to-end forward passes exactly (`ViT full vs split max abs diff = 0.00e+00`, `ResNet-18 full vs split max abs diff = 0.00e+00`). Every exported `*_ui.pt` was also validated on raw RGB images via `_verify_full_ui_parity` and [`test_all_9_ui_models.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/test_all_9_ui_models.py).
- **Zero-Leakage 7-Fold LOSO Protocol:** All `12` model variants use the identical 7-session A2 partition (`6` training sessions, `1` held-out test session). To prevent using test data for early stopping while ensuring both `State` and `Final` exist in validation:
  - When `S_test` is in `{"MATH-SESSION", "math_test_frames"}`, internal validation session is `S_val = "matrix-sesson"` (`42` frames, `2 Final + 3 State`).
  - For all other 5 folds, `S_val = "math_test_frames"` (`80` frames, `2 Final + 3 State`).
  - Training runs strictly on the remaining `5` sessions (`~720–1,184` frames per fold). **Training accuracy (`Mean_Train_Acc`, `UI_FullTrain_Acc`) is never compared against held-out LOSO metrics as generalization evidence.**

---

## 4. Training & Internal-Validation Learning Curves

Mean metrics averaged across active folds per epoch from [`all_12_visual_mean_curves.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/visual_results/all_12_visual_mean_curves.csv) (`train_loss / train_acc / val_loss / val_acc / val_macro_f1`). Highlighted anomaly: **partial fine-tuning rapidly fits training frames (`train_acc -> 0.89–0.90` on CNN/CNN+GRU/CNN+LSTM) while validation loss stagnates or worsens (`1.36–1.66`)** relative to frozen hybrids where `val_loss` smoothly declines (`1.27 -> 1.02` on `CNN+GRU Frozen`).

| Model (`Variant`) | Best Ep (Mean/Med) | Ep 1 (`TrL / TrAcc / VaL / VaMF1`) | Ep 4 (`TrL / TrAcc / VaL / VaMF1`) | Ep 8 (`TrL / TrAcc / VaL / VaMF1`) | Ep 12 (`TrL / TrAcc / VaL / VaMF1`) | Final Mean (`TrLoss / TrAcc`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CNN (Frozen)` | `6.7 / 7` | `1.254 / 0.407 / 1.348 / 0.173` | `1.121 / 0.497 / 1.295 / 0.211` | `1.055 / 0.558 / 1.303 / 0.158` | `1.030 / 0.651 / 1.339 / 0.219` | `1.0810 / 0.7562` |
| `CNN (Partial-FT)` | `7.7 / 8` | `1.246 / 0.487 / 1.366 / 0.201` | `1.001 / 0.679 / 1.340 / 0.292` | `0.867 / 0.790 / 1.360 / 0.314` | `0.827 / 0.848 / 1.390 / 0.262` | `0.8564 / 0.7836` |
| `ViT (Frozen)` | `4.6 / 5` | `1.275 / 0.300 / 1.390 / 0.159` | `1.087 / 0.460 / 1.369 / 0.138` | `1.032 / 0.547 / 1.403 / 0.139` | `0.990 / 0.583 / 1.404 / 0.125` | `1.1261 / 0.5609` |
| `ViT (Partial-FT)` | `4.1 / 1` | `1.323 / 0.421 / 1.425 / 0.190` | `1.148 / 0.609 / 1.520 / 0.143` | `1.063 / 0.738 / 1.556 / 0.152` | `0.961 / 0.716 / 1.208 / 0.403` | `1.1666 / 0.6932` |
| `ViT + GRU (Frozen)` | `12.9 / 13` | `1.256 / 0.218 / 1.267 / 0.068` | `1.065 / 0.263 / 1.188 / 0.302` | `0.979 / 0.501 / 1.170 / 0.303` | `0.895 / 0.527 / 1.182 / 0.356` | `0.9161 / 0.5608` |
| `ViT + GRU (Partial-FT)` | `6.4 / 6` | `1.258 / 0.285 / 1.245 / 0.190` | `1.042 / 0.408 / 1.169 / 0.289` | `0.951 / 0.564 / 1.161 / 0.274` | `0.917 / 0.625 / 1.210 / 0.316` | `0.9739 / 0.5291` |
| `ViT + LSTM (Frozen)` | `14.6 / 18` | `1.262 / 0.211 / 1.283 / 0.036` | `1.098 / 0.204 / 1.220 / 0.183` | `1.017 / 0.467 / 1.194 / 0.205` | `0.957 / 0.530 / 1.192 / 0.318` | `0.9294 / 0.5428` |
| `ViT + LSTM (Partial-FT)` | `7.3 / 6` | `1.264 / 0.246 / 1.266 / 0.048` | `1.078 / 0.345 / 1.164 / 0.204` | `0.987 / 0.482 / 1.163 / 0.219` | `0.921 / 0.554 / 1.051 / 0.366` | `0.9718 / 0.3930` |
| `CNN + GRU (Frozen)` | `15.9 / 18` | `1.262 / 0.198 / 1.278 / 0.076` | `1.063 / 0.325 / 1.199 / 0.237` | `0.986 / 0.531 / 1.179 / 0.241` | `0.938 / 0.536 / 1.170 / 0.332` | `0.8895 / 0.6635` |
| `CNN + GRU (Partial-FT)` | `11.9 / 13` | `1.271 / 0.345 / 1.373 / 0.141` | `0.882 / 0.697 / 1.504 / 0.273` | `0.751 / 0.810 / 1.411 / 0.403` | `0.699 / 0.869 / 1.414 / 0.360` | `0.8906 / 0.8129` |
| `CNN + LSTM (Frozen)` | `16.7 / 17` | `1.269 / 0.263 / 1.274 / 0.036` | `1.091 / 0.192 / 1.209 / 0.153` | `1.006 / 0.459 / 1.198 / 0.265` | `0.952 / 0.538 / 1.178 / 0.326` | `0.9011 / 0.6322` |
| `CNN + LSTM (Partial-FT)` | `9.1 / 9` | `1.276 / 0.398 / 1.333 / 0.094` | `0.932 / 0.664 / 1.493 / 0.239` | `0.766 / 0.824 / 1.534 / 0.311` | `0.716 / 0.868 / 1.572 / 0.320` | `0.9446 / 0.7642` |

Note: `Ep 12+` averages reflect only folds whose early-stopping patience had not terminated (`CNN + GRU Frozen` continued smoothly to `val_loss=1.024 / val_macro_f1=0.491` by epochs `21–25`). Notice `ViT Partial-FT` stopped at median epoch `1` (`Mean_Best_Epoch = 4.1`) because fine-tuning `7.19M` ViT parameters degraded `S_val` immediately on most folds (`UI_FullTrain_Acc` reached only `0.5680` at epoch `6` vs `0.8323` on `CNN Partial-FT`).

---

## 5. Pooled LOSO Performance Comparison (Visual/Hybrid Models vs Existing Baselines)

All metrics computed across concatenated held-out test folds (`N = 1,264`: `1,138 Bg`, `56 State`, `70 Final`) using `argmax` for 3-class metrics (`all_12_visual_loso_summary.csv` & `loso_3cls_results.csv`):

| Model Family | Variant / Features | `Acc_3cls` | `Macro_P` | `Macro_R` | `Macro_F1` | `Bg_F1` | `Bg_FPR` | `State (P / R / F1)` | `Final (P / R / F1)` | `BinProj (F1 / ROC / PR)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN** | `Frozen` | `0.4652` | `0.3705` | `0.4588` | `0.3121` | `0.6166` | `0.5343` | `0.052 / 0.411 / 0.092` | `0.148 / 0.500 / 0.228` | `0.185 / 0.610 / 0.228` |
| **CNN** | `Partial-FT` | `0.2777` | `0.3776` | `0.5145` | `0.2429` | `0.3762` | `0.7636` | `0.055 / 0.679 / 0.102` | `0.157 / 0.629 / 0.251` | `0.188 / 0.636 / 0.226` |
| **ViT** | `Frozen` | `0.5815` | `0.3756` | `0.4748` | `0.3540` | `0.7232` | `0.4007` | `0.066 / 0.339 / 0.111` | `0.149 / 0.486 / 0.228` | `0.187 / 0.554 / 0.117` |
| **ViT** | `Partial-FT` | `0.6052` | `0.3788` | `0.4901` | `0.3625` | `0.7438` | `0.3761` | `0.080 / 0.304 / 0.126` | `0.136 / 0.543 / 0.217` | `0.210 / 0.576 / 0.123` |
| **ViT + GRU** | `Frozen` | `0.5277` | `0.4075` | `0.5737` | **`0.3730`** | `0.6674` | `0.4824` | `0.063 / 0.446 / 0.111` | `0.220 / 0.757 / 0.341` | **`0.231`** / `0.634 / 0.183` |
| **ViT + GRU** | `Partial-FT` | `0.2524` | **`0.4559`** | `0.5555` | `0.3084` | `0.3278` | `0.8014` | `0.044 / 0.696 / 0.083` | **`0.386 / 0.771 / 0.514`** | `0.193 / 0.660 / 0.365` |
| **ViT + LSTM** | `Frozen` | `0.2397` | `0.4148` | `0.5308` | `0.2711` | `0.3123` | `0.8111` | `0.047 / 0.732 / 0.089` | `0.298 / 0.671 / 0.412` | `0.177 / 0.613 / 0.300` |
| **ViT + LSTM** | `Partial-FT` | `0.2967` | `0.3979` | `0.5203` | `0.2743` | `0.4027` | `0.7425` | `0.050 / 0.661 / 0.093` | `0.220 / 0.643 / 0.327` | `0.190 / 0.645 / 0.261` |
| **CNN + GRU** | `Frozen` | `0.3315` | `0.4194` | **`0.5985`** | `0.3071` | `0.4381` | `0.7153` | `0.060 / 0.768 / 0.112` | `0.248 / 0.743 / 0.371` | `0.208` / **`0.699 / 0.377`** |
| **CNN + GRU** | `Partial-FT` | `0.2848` | `0.3579` | `0.4629` | `0.2151` | `0.3936` | `0.7504` | `0.050 / 0.268 / 0.084` | `0.093 / 0.871 / 0.167` | `0.194 / 0.626 / 0.293` |
| **CNN + LSTM** | `Frozen` | `0.3180` | `0.4267` | `0.5744` | `0.3114` | `0.4231` | `0.7267` | `0.055 / 0.750 / 0.103` | `0.288 / 0.700 / 0.408` | `0.199 / 0.671 / 0.310` |
| **CNN + LSTM** | `Partial-FT` | `0.2824` | `0.3479` | `0.4323` | `0.2132` | `0.3967` | `0.7460` | `0.057 / 0.357 / 0.099` | `0.081 / 0.686 / 0.144` | `0.179 / 0.599 / 0.276` |
| *Baseline: XGBoost* | `CausalCompact` (46d Frame) | `0.6511` | `—` | `—` | `0.3206` | `0.7923` | `0.2944` | `0.079 / 0.125 / 0.097` | `0.046 / 0.186 / 0.073` | `0.160 / 0.576 / 0.129` |
| *Baseline: Uni-GRU* | `CausalCompact` (46d Seq) | `0.5142` | `—` | `—` | `0.2817` | `0.6816` | `0.4525` | `0.065 / 0.161 / 0.092` | `0.041 / 0.257 / 0.071` | `0.169 / 0.563 / 0.147` |
| *Baseline: Uni-LSTM* | `CausalCompact` (46d Seq) | `0.4913` | `—` | `—` | `0.2720` | `0.6604` | `0.4780` | `0.061 / 0.143 / 0.086` | `0.040 / 0.271 / 0.070` | `0.162 / 0.535 / 0.167` |
| *Baseline: Bi-GRU* | `CausalCompact_BiDir` (46d) | `0.8703` | `—` | `—` | `0.4868` | `0.9386` | `0.0598` | `0.095 / 0.143 / 0.114` | `0.579 / 0.314 / 0.407` | `0.436 / 0.818 / 0.416` |
| *Baseline: XGBoost* | `OfflineCompact` (72d) | `0.8790` | `—` | `—` | `0.5896` | `0.9339` | `0.0756` | `0.052 / 0.071 / 0.060` | `0.764 / 0.786 / 0.775` | `0.458 / 0.843 / 0.488` |
| *Baseline: Bi-GRU* | `OfflineCompact` (72d) | `0.8908` | `—` | `—` | `0.6152` | `0.9424` | `0.0659` | `0.120 / 0.161 / 0.137` | `0.761 / 0.771 / 0.766` | `0.522 / 0.838 / 0.468` |
| *Baseline: Bi-GRU* | `OfflinePlusViT16` (88d) | `0.9011` | `—` | `—` | **`0.6161`** | `0.9485` | **`0.0536`** | `0.136 / 0.143 / 0.139` | `0.750 / 0.771 / 0.761` | **`0.545`** / `0.831 / 0.452` |
| *Baseline: Bi-LSTM* | `OfflinePlusViT16` (88d) | `0.8845` | `—` | `—` | `0.6020` | `0.9398` | `0.0738` | `0.141 / 0.196 / 0.164` | `0.654 / 0.757 / 0.702` | `0.526 / 0.836 / 0.422` |

### 3×3 Confusion Matrices (`[[Bg->0,1,2], [St->0,1,2], [Fin->0,1,2]]`)

| Model | `Frozen` CM (`argmax`) | `Partial-FT` CM (`argmax`) |
| :--- | :--- | :--- |
| **CNN** | `[[530, 409, 199], [30, 23, 3], [21, 14, 35]]` | `[[269, 636, 233], [14, 38, 4], [9, 17, 44]]` |
| **ViT** | `[[682, 262, 194], [37, 19, 0], [29, 7, 34]]` | `[[710, 188, 240], [37, 17, 2], [24, 8, 38]]` |
| **ViT + GRU** | `[[589, 362, 187], [30, 25, 1], [8, 9, 53]]` | `[[226, 830, 82], [13, 39, 4], [2, 14, 54]]` |
| **ViT + LSTM** | `[[215, 813, 110], [14, 41, 1], [10, 13, 47]]` | `[[293, 686, 159], [18, 37, 1], [6, 19, 45]]` |
| **CNN + GRU** | `[[324, 657, 157], [12, 43, 1], [5, 13, 52]]` | `[[284, 278, 576], [19, 15, 22], [2, 7, 61]]` |
| **CNN + LSTM** | `[[311, 706, 121], [14, 42, 0], [7, 14, 49]]` | `[[289, 319, 530], [19, 20, 17], [11, 11, 48]]` |

- **Confusion Structure Insight:** Under balanced class weights on raw visuals, every model over-predicts `State` or `Final` onto background frames (`Bg -> State` reaches `657–830` frames on `CNN+GRU Frozen`, `CNN+LSTM Frozen`, `ViT+LSTM Frozen`, `ViT+GRU Partial-FT`, pushing `Bg_FPR` to `40%–81%` vs `5.4%` in `BiGRU OfflinePlusViT16`). Meanwhile, adding a BiRNN on top of ViT/CNN **cuts missed `Final` keyframes sharply** (`ViT Frozen 29 FN -> ViT+GRU Frozen 8 FN`; `CNN Frozen 21 FN -> CNN+GRU Frozen 5 FN`) and yields genuine separation between `State` and `Final` (`[St->Fin] <= 4` for all frozen models).

---

## 6. Per-Session Breakdown & Failure Diagnostics (`all_12_visual_per_session.csv`)

Selected key architectures evaluated per held-out session under default 3-class `argmax`:

| Model (`Variant`) | `slides_AA` (`N=225, 33F`) `F1 / FinF1 / FPR / ROC` | `linear_algebra` (`34, 12F+7S`) `F1 / FinF1 / FPR` | `matrix-sesson` (`42, 2F+3S`) `F1 / StF1 / FinF1` | `MATH-SESSION` (`505, 9F+26S`) `F1 / StF1 / FinF1 / FPR` | `math_test_frames` (`80, 2F+3S`) `F1 / FinF1 / FPR` | `CODING_SESSION` (`334, 12F+13S`) `F1 / StF1 / FinF1 / ROC` | `coding_test` (`44, 4S`) `F1 / StF1 / ROC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CNN (Frozen)` | `0.256 / 0.249 / 1.000 / 0.854` | `0.174 / 0.250 / 0.133` | `0.364 / 0.444 / 0.000` | `0.095 / 0.090 / 0.154 / 0.268` | `0.080 / 0.000 / 0.573` | `0.174 / 0.095 / 0.000 / 0.741` | `0.546 / 0.000 / 0.906` |
| `CNN (Partial-FT)` | `0.256 / 0.256 / 1.000 / 0.769` | `0.629 / 0.560 / 0.333` | `0.286 / 0.000 / 0.500` | `0.124 / 0.107 / 0.120 / 0.732` | `0.122 / 0.000 / 0.960` | `0.171 / 0.093 / 0.000 / 0.700` | `0.316 / 0.316 / 0.788` |
| `ViT (Frozen)` | `0.256 / 0.256 / 1.000 / 0.370` | `0.250 / 0.133 / 0.133` | `0.217 / 0.136 / 0.000` | `0.116 / 0.110 / 0.000 / 0.270` | `0.118 / 0.000 / 1.000` | `0.000 / 0.000 / 0.000 / 0.282` | `0.286 / 0.286 / 0.844` |
| `ViT (Partial-FT)` | `0.256 / 0.256 / 1.000 / 0.398` | `0.638 / 0.400 / 0.867` | `0.000 / 0.000 / 0.000` | `0.119 / 0.095 / 0.063 / 0.328` | `0.127 / 0.000 / 0.920` | `0.000 / 0.000 / 0.000 / 0.280` | `0.000 / 0.000 / 0.494` |
| `ViT + GRU (Frozen)` | `0.256 / 0.285 / 1.000 / 0.764` | `0.429 / 0.571 / 0.200` | `0.500 / 0.333 / 0.667` | `0.219 / 0.136 / 0.640 / 0.306` | `0.118 / 0.800 / 1.000` | `0.199 / 0.076 / 0.211 / 0.694` | `0.286 / 0.320 / 0.750` |
| `ViT + GRU (Partial)` | `0.256 / 0.532 / 1.000 / 0.974` | `0.578 / 0.526 / 0.867` | `0.213 / 0.136 / 0.667` | `0.134 / 0.093 / 0.696 / 0.698` | `0.118 / 0.667 / 1.000` | `0.172 / 0.094 / 0.000 / 0.744` | `0.229 / 0.258 / 0.794` |
| `CNN + GRU (Frozen)` | `0.304 / 0.314 / 0.787 / 0.964` | `0.533 / 0.696 / 0.200` | `0.526 / 0.462 / 0.667` | `0.136 / 0.105 / 0.667 / 0.800` | `0.151 / 0.800 / 0.587` | `0.186 / 0.101 / 0.000 / 0.752` | `0.400 / 0.471 / 0.831` |
| `CNN + GRU (Partial)` | `0.256 / 0.257 / 1.000 / 0.892` | `0.513 / 0.640 / 0.667` | `0.571 / 0.000 / 1.000` | `0.134 / 0.096 / 0.049 / 0.904` | `0.316 / 0.333 / 0.147` | `0.168 / 0.055 / 0.152 / 0.661` | `0.316 / 0.316 / 0.738` |
| `CNN + LSTM (Frozen)` | `0.256 / 0.371 / 1.000 / 0.931` | `0.552 / 0.727 / 0.133` | `0.400 / 0.286 / 0.667` | `0.143 / 0.114 / 0.533 / 0.647` | `0.130 / 1.000 / 0.893` | `0.173 / 0.094 / 0.000 / 0.706` | `0.400 / 0.471 / 0.763` |

*(Where `F1` is `Bin_F1`, `StF1` is `State_F1`, `FinF1` is `Final_F1`, `FPR` is `Bg_FPR`, `ROC` is `ROC_AUC`.)*

- **Critical Failure Patterns:**
  1. **`slides_AA` Threshold Collapse (`Bg_FPR = 1.000` on `11/12` runs):** Without any training slide session remaining when `slides_AA` is held out (all other 6 sessions are coding or blackboard math/linalg), every single ViT and standalone CNN flags `225 / 225` frames of `slides_AA` as keyframes under balanced training weights. Only `CNN + GRU (Frozen)` filters `41` slide background frames (`Pred_K = 184/225, ROC_AUC = 0.9640`), while `ViT (Frozen/Partial)` produces `ROC_AUC = 0.3695–0.3982` (worse than random ranking on held-out slides!).
  2. **Coding Session Blindness (`ViT ROC = 0.28`, `0/12` Final F1 on `CODING_SESSION`):** `ViT` scores `ROC_AUC = 0.2821` (inverted predictions) on `CODING_SESSION` because `16x16` patch downsampling (`224x224`) blurs single-line IDE code additions across dark editor backgrounds. Adding ResNet + RNN (`CNN+GRU Frozen`, `CNN+LSTM Frozen`) restores ranking (`ROC_AUC = 0.706–0.752`), even though `argmax` defaults to `State` (`Final_F1 = 0.000` on frozen hybrids because `CODING_SESSION` has penultimate `final` labels 1–4 frames before group end).
  3. **Domain Strength Split:** ResNet + BiRNN generalizes best to **Mathematics & Linear Algebra** (`Final_F1 = 0.64–0.80` on `MATH-SESSION`/`math_test_frames`, `0.67–0.73` on `LinAlg_Matrix`), where end-of-derivation frames visually terminate progressive blackboard fills.

---

## 7. Budget-Matched Evaluation (`K = 126` and `K = 254`)

- **How `K` Is Applied (Exact Methodology Parity):** Identical to [`run_pilot.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/run_pilot.py) and `evaluate_3cls_full()` in [`visual_common.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/visual_common.py): across all `1,264` concatenated LOSO test frames, each frame is scored by its predicted non-background keyframe score `kf_score = P(state) + P(final) = 1 - P(bg)`, sorted strictly descending via stable mergesort `np.argsort(kf_score, kind="mergesort")[::-1][:K]`, and evaluated globally and per domain (`Slides`: 33 GT, `LinAlg_Matrix`: 24 GT, `Math`: 40 GT, `Coding`: 29 GT).

| Model (`Regime / Variant`) | Score Type | `K126 TP` | `K126 F1` | `K126 FinR / StR` | `K126 Domains (Sl / LA / Ma / Co F1)` | `K254 TP` | `K254 F1` | `K254 FinR / StR` | `K254 Domains (Sl / LA / Ma / Co F1)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Frozen L2.2 `Mode E1` (Prod)** | Heuristic (`K=254`) | `—` | `—` | `—` | `—` | `66` | `0.3474` | `0.800 / 0.179` | `0.717 / 0.533 / 0.228 / 0.070` |
| **`CNN` (`Frozen`)** | 3Cls Visual | `32` | `0.2540` | `0.457 / 0.000` | `0.403 / 0.000 / 0.000 / 0.000` | `42` | `0.2211` | `0.557 / 0.054` | `0.296 / 0.077 / 0.042 / 0.169` |
| **`CNN` (`Partial-FT`)** | 3Cls Visual | `30` | `0.2381` | `0.429 / 0.000` | `0.348 / 0.214 / 0.000 / 0.000` | `43` | `0.2263` | `0.571 / 0.054` | `0.266 / 0.267 / 0.000 / 0.194` |
| **`ViT` (`Frozen`)** | 3Cls Visual | `14` | `0.1111` | `0.200 / 0.000` | `0.176 / 0.000 / 0.000 / 0.000` | `36` | `0.1895` | `0.500 / 0.018` | `0.256 / 0.154 / 0.030 / 0.000` |
| **`ViT` (`Partial-FT`)** | 3Cls Visual | `16` | `0.1270` | `0.229 / 0.000` | `0.197 / 0.000 / 0.043 / 0.000` | `34` | `0.1789` | `0.471 / 0.018` | `0.258 / 0.000 / 0.051 / 0.000` |
| **`ViT + GRU` (`Frozen`)** | 3Cls HybridSeq | `31` | `0.2460` | `0.414 / 0.036` | `0.457 / 0.333 / 0.102 / 0.000` | `41` | `0.2158` | `0.557 / 0.036` | `0.282 / 0.387 / 0.097 / 0.000` |
| **`ViT + GRU` (`Partial-FT`)** | 3Cls HybridSeq | `36` | `0.2857` | `0.500 / 0.018` | `0.431 / 0.000 / 0.136 / 0.000` | `36` | `0.1895` | `0.500 / 0.018` | `0.258 / 0.000 / 0.090 / 0.000` |
| **`ViT + LSTM` (`Frozen`)** | 3Cls HybridSeq | `31` | `0.2460` | `0.443 / 0.000` | `0.380 / 0.000 / 0.049 / 0.000` | `39` | `0.2053` | `0.529 / 0.036` | `0.271 / 0.080 / 0.125 / 0.000` |
| **`ViT + LSTM` (`Partial-FT`)** | 3Cls HybridSeq | `36` | `0.2857` | `0.500 / 0.018` | `0.395 / 0.222 / 0.136 / 0.000` | `41` | `0.2158` | `0.571 / 0.018` | `0.287 / 0.345 / 0.067 / 0.000` |
| **`CNN + GRU` (`Frozen`)** | 3Cls HybridSeq | **`41`** | **`0.3254`** | **`0.571 / 0.018`** | `0.561 / 0.286 / 0.128 / 0.000` | `52` | `0.2737` | `0.600 / 0.179` | `0.444 / 0.276 / 0.168 / 0.100` |
| **`CNN + GRU` (`Partial-FT`)** | 3Cls HybridSeq | `38` | `0.3016` | `0.457 / 0.107` | **`0.722`** / `0.080 / 0.177 / 0.000` | `51` | `0.2684` | `0.586 / 0.179` | **`0.583`** / `0.154 / 0.166 / 0.059` |
| **`CNN + LSTM` (`Frozen`)** | 3Cls HybridSeq | `35` | `0.2778` | `0.500 / 0.000` | `0.427 / 0.154 / 0.048 / 0.000` | **`55`** | **`0.2895`** | **`0.657 / 0.161`** | `0.353 / 0.333 / 0.200 / 0.212` |
| **`CNN + LSTM` (`Partial-FT`)** | 3Cls HybridSeq | `37` | `0.2937` | `0.471 / 0.071` | `0.577 / 0.000 / 0.177 / 0.000` | `45` | `0.2368` | `0.500 / 0.179` | `0.397 / 0.000 / 0.162 / 0.063` |
| *LOSO: `XGB CausalCompact`* | 3Cls Tabular | `—` (`Bin 16`) | `—` (`0.127`) | `0.114 / 0.143` | `0.063 / 0.267 / 0.155 / 0.048` | `—` (`Bin 26`) | `—` (`0.137`) | `0.186 / 0.232` | `0.051 / 0.313 / 0.146 / 0.127` |
| *LOSO: `Uni-GRU CausalCompact`* | 3Cls CausalSeq | `20` | `0.1587` | `0.100 / 0.232` | `0.000 / 0.457 / 0.155 / 0.000` | `37` | `0.1947` | `0.243 / 0.357` | `0.130 / 0.513 / 0.182 / 0.000` |
| *LOSO: `Uni-LSTM CausalCompact`* | 3Cls CausalSeq | `18` | `0.1429` | `0.114 / 0.179` | `0.000 / 0.410 / 0.133 / 0.000` | `35` | `0.1842` | `0.200 / 0.375` | `0.000 / 0.522 / 0.156 / 0.125` |
| *LOSO: `BiGRU Causal_BiDir`* | 3Cls OfflineSeq | `58` | `0.4603` | `0.657 / 0.214` | `0.739 / 0.585 / 0.419 / 0.067` | `79` | `0.4158` | `0.886 / 0.304` | `0.654 / 0.575 / 0.354 / 0.150` |
| *LOSO: `BiGRU OfflineCompact`* | 3Cls OfflineSeq | **`70`** | **`0.5556`** | `0.843 / 0.196` | **`0.777`** / `0.755 / 0.444 / 0.167` | `82` | `0.4316` | `0.886 / 0.357` | `0.496 / 0.640 / 0.492 / 0.168` |
| *LOSO: `BiLSTM Offline+ViT16`* | 3Cls OfflineSeq | `64` | `0.5079` | `0.757 / 0.196` | `0.727 / 0.800 / 0.436 / 0.158` | **`90`** | **`0.4737`** | **`0.943 / 0.429`** | `0.667 / 0.658 / 0.500 / 0.229` |

Key observation: at global `K=126`, **EVERY visual/hybrid model concentrates top confidence heavily on `Slides`** (where `100%` slide frames saturate probability near `1.0`), leaving `0 / 29` `Coding` frames selected by **any** of the 12 visual models at `K = 126`, and `0 / 29` `Coding` frames for **every ViT model even at `K = 254`**! Only ResNet + RNN (`CNN+LSTM Frozen`, `K254 Coding TP=12, F1=0.2124`) retains competitive coding ranking once `K=254` opens beyond Slides/Math.

---

## 8. Direct Answers to All Nine Research Questions (Section 11)

1. **Does CNN outperform ViT as a standalone visual classifier?**
   - **Mixed by metric: No on 3-class `argmax` Macro-F1; Yes on probability ranking and `K = 126` / `K = 254` budget selection.**
   - `ViT` achieves higher 3-class `Macro_F1` (`0.3540` frozen / `0.3625` partial vs `CNN` `0.3121` / `0.2429`) solely because `ViT` rejects more non-keyframe background frames (`Bg_FPR = 0.376–0.401` vs `0.534–0.764`), whereas `CNN` ranks true keyframes much better (`BinProj_ROC = 0.610–0.636` vs `ViT 0.554–0.576`, `PR_AUC = 0.228` vs `0.117`), **doubling ViT at `K = 126` (`F1 = 0.2540` / `32 TP` vs `0.1111` / `14 TP`)** and staying higher at `K = 254` (`0.2211–0.2263` vs `0.1789–0.1895`). ResNet-18 feature maps preserve fine text/coding edges (`Coding ROC = 0.74–0.91`), whereas `224x224` ViT (`16x16` patch grid) collapses on `CODING_SESSION` (`ROC = 0.28`).
2. **Does `ViT + GRU` outperform standalone `GRU`?**
   - **Yes vs strictly causal `Uni-GRU` (`CausalCompact` / `CausalPlusViT16`); No vs bidirectional `BiGRU` on engineered features.**
   - `ViT + GRU` beats 3-class `Uni-GRU CausalCompact` on `Macro_F1` (`0.3730` vs `0.2817`), `Final_F1` (`0.341–0.514` vs `0.071`), `ROC_AUC` (`0.634–0.660` vs `0.563`), `K126_F1` (`0.246–0.286` vs `0.159`), and `K254_F1` (`0.216` vs `0.195`). However, engineered-feature `BiGRU CausalCompact_BiDir` (`Macro_F1 = 0.4868, K126 = 0.4603`) and `BiGRU OfflineCompact` (`Macro_F1 = 0.6152, K126 = 0.5556`) beat `ViT + GRU` cleanly by `+0.24` Macro-F1 and `+0.31` K=126 F1.
3. **Does `ViT + LSTM` outperform standalone `LSTM`?**
   - **Parity / slight edge vs `Uni-LSTM CausalCompact`; decisively worse than `BiLSTM` on engineered features.**
   - `ViT + LSTM (Frozen/Partial)` matches `Uni-LSTM CausalCompact` in `Macro_F1` (`0.271–0.274` vs `0.272`) while heavily outperforming it in `Final_F1` (`0.327–0.412` vs `0.070`), `ROC_AUC` (`0.613–0.645` vs `0.535`), `K126_F1` (`0.246–0.286` vs `0.143`), and `K254_F1` (`0.205–0.216` vs `0.184`), though at much worse `Bg_FPR` (`0.74–0.81` vs `0.48`). Compared to engineered `BiLSTM` (`Macro_F1 = 0.541–0.610, K254_F1 = 0.474`), `ViT + LSTM` loses dramatically.
4. **Does `CNN + GRU` outperform standalone `GRU`?**
   - **Yes vs `Uni-GRU CausalCompact`; No vs `BiGRU` on engineered features.**
   - `CNN + GRU (Frozen)` outperforms `Uni-GRU CausalCompact` on `Macro_F1` (`0.3071` vs `0.2817`), `Final_F1` (`0.371` vs `0.071`), `ROC_AUC` (`0.699` vs `0.563`, best among ALL 12 visual models), `K126_F1` (`0.3254` vs `0.1587`, `+21 TP`), and `K254_F1` (`0.2737` vs `0.1947`). Yet it still trails engineered `BiGRU OfflineCompact` (`K126_F1 = 0.5556`, `Macro_F1 = 0.6152`). Note `CNN + GRU (Partial-FT)` overfits severely and drops below `Uni-GRU` in `Macro_F1` (`0.2151` vs `0.2817`).
5. **Does `CNN + LSTM` outperform standalone `LSTM`?**
   - **Yes (`Frozen`) vs `Uni-LSTM CausalCompact`; No vs engineered `BiLSTM`.**
   - `CNN + LSTM (Frozen)` beats `Uni-LSTM CausalCompact` across `Macro_F1` (`0.3114` vs `0.2720`), `Final_F1` (`0.408` vs `0.070`), `ROC_AUC` (`0.671` vs `0.535`), `K126_F1` (`0.2778` vs `0.1429`), and `K254_F1` (`0.2895` / `55 TP` vs `0.1842` / `35 TP`, best overall visual `K=254` model including `Coding F1 = 0.2124`). Partial-FT (`0.2132` Macro-F1) again overfits below `Uni-LSTM`.
6. **Does GRU consistently outperform LSTM when using the same visual encoder?**
   - **Yes in probability ranking (`ROC_AUC`, `PR_AUC`, `K = 126`) and `ViT` Macro-F1, but NOT monotonically across every `K=254` or `Partial-FT` cell.**
   - *ViT Backbone:* `ViT + GRU (Frozen)` beats `ViT + LSTM (Frozen)` cleanly on `Macro_F1` (`0.3730 vs 0.2711`), `Bg_FPR` (`0.482 vs 0.811`), `ROC_AUC` (`0.634 vs 0.613`), and `K254_F1` (`0.216 vs 0.205`); under `Partial-FT`, `GRU` still leads `Macro_F1` (`0.308 vs 0.274`), `Final_F1` (`0.514 vs 0.327`), and `ROC` (`0.660 vs 0.645`), while `ViT + LSTM (Partial)` edges `K254_F1` (`0.216 vs 0.190`).
   - *CNN Backbone:* `CNN + GRU (Frozen)` outperforms `CNN + LSTM (Frozen)` on `ROC_AUC` (`0.6985 vs 0.6713`), `PR_AUC` (`0.3774 vs 0.3101`), and `K126_F1` (`0.3254 vs 0.2778`), while `CNN + LSTM (Frozen)` slightly edges `Macro_F1` (`0.3114 vs 0.3071`) and leads `K254_F1` (`0.2895 vs 0.2737`). Gated simplicity makes GRU generally better calibrated and slightly more sample-efficient here.
7. **Does partial fine-tuning improve unseen-session performance compared with frozen feature extraction?**
   - **Mostly NO — on 6 training videos, unfreezing `7.1M–8.4M` parameters overwhelmingly increases overfitting and degrades LOSO generalization.**
   - Only `ViT` standalone improves slightly (`Macro_F1 +0.0085`, `K126 +0.0159`), and `ViT + GRU Partial-FT` boosts `Final_F1` (`0.3408 -> 0.5143`, `K126 +0.0397`) — **at the cost of collapsing background specificity (`Bg_FPR 0.482 -> 0.801`, `Macro_F1 -0.0646`)**. Every CNN partial fine-tune drops sharply in `Macro_F1` (`CNN -0.0692`, `CNN+GRU -0.0920`, `CNN+LSTM -0.0982`) and drives `Bg_FPR` to `74.6%–76.4%`.
8. **Which model handles `State` and `Final` labels better?**
   - **Visual hybrids vs Engineered baselines reveal a stark role trade-off:**
     - **Best `Final` (`argmax` F1 / LOSO precision-recall balance):** Engineered-feature `XGBoost OfflineCompact` (`0.7746`) and `BiGRU OfflineCompact` (`0.7660`) dominate all visual models; among visual models, **`ViT + GRU (Partial-FT)`** (`Final_F1 = 0.5143, P=0.386, R=0.771`) and **`ViT + LSTM (Frozen)`** (`0.4123`) lead `Final_F1`, while `CNN + GRU (Partial-FT)` achieves `87.1%` recall at `9.3%` precision (`Final_F1 = 0.167`).
     - **Best `State`:** Among visual models, **`CNN + GRU (Frozen)`** reaches the highest raw `State` recall (`76.8%`, `43/56`) and `State_F1` (`0.1118`, tied with `ViT Frozen 0.1105`), while `ViT (Partial-FT)` edges `State_F1` (`0.1264`, only `30.4%` recall). Still, **`BiLSTM OfflinePlusViT16`** leads everything cleanly at `State_F1 = 0.1642` and **`K254 State_Rec = 0.4286`** (more than 2x the best visual model `0.1786`).
9. **Which model generalizes best to unseen Coding and Mathematics sessions?**
   - **Across all 9 architectures:** **`BiLSTM OfflinePlusViT16` / `BiGRU OfflineCompact`** (Math `K126 F1 = 0.444, K254 F1 = 0.500`; Coding `K254 F1 = 0.2286`).
   - **Strictly among the 6 visual/hybrid architectures:**
     - **Best on Unseen Mathematics (`MATH-SESSION` + `math_test_frames` + `LinAlg_Matrix`):** **`CNN + GRU (Frozen)`** (`K126 LinAlg 0.286, Math 0.128`; `K254 Math 0.168`, `MATH-SESSION Final_F1 = 0.667`, `math_test_frames Final_F1 = 0.800`) closely followed by **`CNN + LSTM (Frozen)`** (`K254 Math 0.200, LinAlg 0.333`).
     - **Best on Unseen Coding (`CODING_SESSION` + `coding_test_frames_l1_curated`):** **`CNN + LSTM (Frozen)`** (`K254 Coding TP = 12/29, F1 = 0.2124`; `coding_test ROC = 0.763, Bin_F1 = 0.400`), whereas **every ViT and ViT+RNN model gets `0 / 29` (`F1 = 0.0000`) on Coding at both `K=126` and `K=254`**.

---

## 9. Fine-Tuning Comparison & Overfitting Analysis

| Model (`Partial-FT` minus `Frozen`) | Delta `Train_Acc` | Delta `Acc_3cls` | Delta `Macro_F1` | Delta `Final_F1` | Delta `Bg_FPR` (Lower=Better) | Delta `K126_F1` | Delta `K254_F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN** | `+0.0274` | `-0.1875` | `-0.0692` | `+0.0227` | `+0.2293` *(worse)* | `-0.0159` | `+0.0052` |
| **ViT** | `+0.1323` | `+0.0237` | **`+0.0085`** | `-0.0111` | `-0.0246` *(better)* | `+0.0159` | `-0.0106` |
| **ViT + GRU** | `-0.0317` | `-0.2753` | `-0.0646` | **`+0.1735`** | `+0.3190` *(worse)* | `+0.0397` | `-0.0263` |
| **ViT + LSTM** | `-0.1498` | `+0.0570` | `+0.0032` | `-0.0850` | `-0.0686` *(better)* | `+0.0397` | `+0.0105` |
| **CNN + GRU** | `+0.1494` | `-0.0467` | `-0.0920` | `-0.2040` | `+0.0351` *(worse)* | `-0.0238` | `-0.0053` |
| **CNN + LSTM** | `+0.1320` | `-0.0356` | `-0.0982` | `-0.2639` | `+0.0193` *(worse)* | `+0.0159` | `-0.0527` |

- **Why Deep Visual Transfer Overfits Here:**
  1. **Severe Capacity-to-Sample Ratio:** Unfreezing `ResNet layer4` (`8.45M` params) or `ViT block 11` (`7.16M` params) provides `> 6,000` free parameters **per training image** (`~1,100` frames across `5–6` videos, only `~90–120` positives). `CNN+GRU Partial-FT` pushes training accuracy from `0.6635` to `0.8129` (`UI 0.8212`), memorizing session textures rather than domain-invariant state completion cues.
  2. **Missing Structural Transition Signal:** A keyframe in a lecture video is defined relationally — *"was new content just completed, and does the next frame erase it or leave it unchanged?"* Two visually identical blackboard frames 5s apart can look indistinguishable to a standalone image CNN/ViT (`frame_t` alone cannot see `next_d_ssim`, `ocr_loss`, or dwell time `next_dt_sec`), whereas `OfflineCompact` (`72-d`) explicitly encodes those deltas with just `15K` parameters (`LOSO Macro_F1 = 0.615` vs `0.373`).
  3. **Patch Resolution Bottleneck in ViT-B/16:** Downsampling 1080p/720p lecture slides and dense IDE windows to `224x224` with `16x16` patches destroys single-character code edits (`CODING_SESSION` has average small diffs missed completely by ViT CLS tokens).

---

## 10. Computational Cost Summary

Measured during training (`Total_LOSO_Train_Sec` across 7 folds on `RTX 2060 Max-Q`, sequential cooled execution) and UI runtime validation (`test_all_9_ui_models.py` on `725` frames / `98` groups in `streamlit-session`, `OMP_NUM_THREADS=2`):

| Model Family | Total Params | Trainable Params | 7-Fold LOSO Train Time | Batch Test Infer (`ms/frame`) | Unseen `streamlit-session` (`725` fr) Cold + Infer | Power / Thermal Profile |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `CNN Frozen` / `Partial-FT` | `11.24M` | `67.1K` / `8.46M` | `139.6s` / `181.7s` *(raw imgs)* | `0.833` / `0.742` | `1,134 ms` *(cached warm)* (`25.2s` initial disk/torch init) | Low VRAM (`< 1.2 GB`), cool (`<= 62°C`) |
| `ViT Frozen` / `Partial-FT` | `85.90M` | `100.4K` / `7.19M` | `13.9s` / `160.7s` *(cached views)* | `0.103` / `0.719` | `9,164 ms` / `8,899 ms` *(incl. local ViT weight init)* | High disk weight (`346 MB`), `4–6 GB` full FT risk without chunking |
| `ViT + GRU` / `ViT + LSTM` | `85.87M` | `~70K–76K` / `~7.16M` | `31.5–34.5s` / `150.0–155.2s` | `0.162` / `0.654–0.699` | `9,479 ms` / `9,380–9,426 ms` | Safe under chunked grad checkpointing |
| `CNN + GRU` / `CNN + LSTM` | `11.23M` | `~53K–59K` / `~8.45M` | `34.7–35.7s` / `114.2–128.5s` | `0.163` / `0.372–0.387` | `1,429–1,495 ms` | Fast, ~6× faster UI load/infer than ViT |
| *Baseline `BiGRU OfflineCompact`* | `15,267` | `15,267` | `< 15s` *(tabular)* | `< 0.05` *(cached feats)* | `< 50 ms` | Negligible CPU/GPU overhead |

---

## 11. UI Integration & Validation Status

All **9 architectures** (`GRU`, `LSTM`, `XGBoost`, `CNN`, `ViT`, `ViT + GRU`, `ViT + LSTM`, `CNN + GRU`, `CNN + LSTM`) are integrated into [`modules/l2_supervised_pilot_lab.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/modules/l2_supervised_pilot_lab.py) without modifying production L1/L2.1/L2.2 tabs:

- **Correct Per-Architecture Input Routing:**
  - `XGBoost`: tabular engineered feature matrix (`CausalCompact`, `CausalPlusViT16`, `OfflineCompact`, `OfflinePlusViT16`).
  - `GRU` / `LSTM`: chronological feature sequences per L2.1 group.
  - `CNN` / `ViT`: individual resized `224x224` frame images (`_UIFrameVisualClassifier` in batch chunks `32`).
  - `CNN + GRU` / `CNN + LSTM` / `ViT + GRU` / `ViT + LSTM`: chronological frame-image sequences grouped strictly by L2.1 `group_id` and `pos_in_group` (`_UIHybridVisualRNN` with `pack_padded_sequence`).
- **Pretrained Safety & Zero Retraining on Switch:** Switching architectures, checkpoints (`Frozen` vs `Partial-FT`), sessions, or decision rules (`3-Class Argmax`, `Threshold`, `Top-K`) loads only validated `*_ui.pt` or precomputed `loso_*_preds.csv` files dynamically (any architecture with missing artifacts is automatically hidden).
- **Verified End-to-End via [`test_all_9_ui_models.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/test_all_9_ui_models.py) (`exit 0`, GPU `63°C / 24.3 W`):**
  1. All `9` architectures exposed via `_get_available_architectures()`.
  2. All `12` visual/hybrid `.pt` checkpoints executed live forward passes over `725` unseen images (`streamlit-session`) with zero key mismatches and valid summed probabilities (`prob_kf = prob_state + prob_final`).
  3. All tabular/sequence baselines (`XGB_OfflineCompact_bin`, `GRU_Bi_OfflineCompact_3cls`, `LSTM_Bi_OfflinePlusViT16_3cls`) + LOSO `MATH-SESSION` CSV mappings verified cleanly.
  4. Headless `streamlit.testing.v1.AppTest` passed with **`0` exceptions** across `ViT + GRU`, `CNN + LSTM`, `CNN`, `ViT`, `MATH-SESSION` Held-Out LOSO 3-class mode, and `Compare Trained Models + Frozen E1 Side-by-Side`.

---

## 12. Recommended Next Experiments

1. **Multimodal Feature + Visual Fusion (Hybrid Late/Early Fusion with Engineered Deltas):** Rather than forcing a `11M–86M` visual network to infer temporal deltas indirectly from `224x224` pixel arrays on only `6` training videos, fuse **frozen ResNet-18 embeddings (or higher-res `448x448` patch/crop features for Coding)** concatenated with compact transition/dwell deltas (`d_ssim`, `ocr_loss`, `next_d_ssim`, `log_next_dt`, `rel_pos_in_group`) inside a regularized `BiGRU` (`~20K` params).
2. **Higher-Resolution & Change-Map Inputs (`abs(I_t - I_{t-1})`, `abs(I_t - I_{t+1})`):** Low-resolution `224x224` frames erase single-line IDE code changes. Feeding compact visual difference channels alongside ResNet-18 features directly exposes transient edits vs settled plateaux without fine-tuning `8M` backbone weights.
3. **Expand Annotated Coding & Handwritten Math Sessions First:** Before any heavier neural fine-tuning, annotate **8–12 more Coding and Math sessions** (`4+` Coding, `4+` Math) so held-out LOSO evaluation does not force cross-domain blind extrapolation from single sessions (`slides_AA` had `0` slide sessions in training when held out, causing `Bg_FPR = 1.000`).
4. **Threshold Calibration & Per-Group Soft Selection (`>= 1` / Budgeted Per Group):** Replace unconstrained `argmax` under balanced weights (`Bg_FPR = 40%–81%`) with temperature-scaled probability thresholds or group-aware Top-K decoding matched per video group.

---

## References & Artifact Map

- Audit & Data: [`visual_pilot_audit.md`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/visual_pilot_audit.md), [`pilot_dataset.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/pilot_dataset.csv)
- Shared Pipeline & Scripts: [`visual_common.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/visual_common.py), [`prepare_cool_cache.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/prepare_cool_cache.py), [`train_standalone.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/train_standalone.py), [`train_visual_cool.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/train_visual_cool.py), [`aggregate_visual_results.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/aggregate_visual_results.py)
- Aggregated Visual Results: [`all_12_visual_loso_summary.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/visual_results/all_12_visual_loso_summary.csv), [`all_12_visual_per_session.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/visual_results/all_12_visual_per_session.csv), [`all_12_visual_mean_curves.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/visual_results/all_12_visual_mean_curves.csv)
- Per-Architecture Artifacts: [`models/cnn/`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/models/cnn), [`models/vit/`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/models/vit), [`models/vit_gru/`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/models/vit_gru), [`models/vit_lstm/`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/models/vit_lstm), [`models/cnn_gru/`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/models/cnn_gru), [`models/cnn_lstm/`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/models/cnn_lstm)
- Baseline Comparison References: [`l2_supervised_learning_capacity_pilot.md`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/l2_supervised_learning_capacity_pilot.md), [`loso_3cls_results.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/loso_3cls_results.csv), [`budget_matched_results.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/budget_matched_results.csv)
- UI & Validation: [`modules/l2_supervised_pilot_lab.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/modules/l2_supervised_pilot_lab.py), [`test_all_9_ui_models.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/test_all_9_ui_models.py)

