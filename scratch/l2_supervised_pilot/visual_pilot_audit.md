# Visual & Hybrid Deep Learning Pilot — Pre-Implementation Audit Report

Completed prior to implementing the six architectures (`CNN`, `ViT`, `ViT+GRU`, `ViT+LSTM`, `CNN+GRU`, `CNN+LSTM`).

## 1. Dataset, Ground Truth & Frame Image Verification

- **Universe:** Exact 7-session `approach_a2` partition from [`pilot_dataset.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/pilot_dataset.csv): `1,264` frames across `62` A2 chronological groups, `126` positive keyframes (`70 final`, `56 state`, `1,138 background`).
- **Image Availability:** Verified directly via [`audit_visual_infra.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/audit_visual_infra.py) (`resolve_candidate_image_dir`):
  - `CODING_SESSION/v3_candidate_frames`: `334` images, `0` missing
  - `MATH-SESSION/v3_candidate_frames`: `505` images, `0` missing
  - `coding_test_frames_l1_curated/v3_candidate_frames`: `44` images, `0` missing
  - `linear_algebra_session/v3_candidate_frames`: `34` images, `0` missing
  - `math_test_frames/v3_candidate_frames`: `80` images, `0` missing
  - `matrix-sesson/v3_candidate_frames`: `42` images, `0` missing
  - `slides_AA/v3_candidate_frames`: `225` images, `0` missing
  - Unseen `streamlit-session/v3_candidate_frames`: `725` images, `0` missing (`total missing = 0`).

## 2. Pretrained Backbones, Cache & Critical Load Bug Discovery

- **ViT-B/16 (`google/vit-base-patch16-224`):**
  - Already cached locally under `C:\Users\S-A-G-A-R\.cache\huggingface\hub\models--google--vit-base-patch16-224\snapshots\3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3\model.safetensors` (`346.3 MB`). Total params: `86,389,248`; expected input: `224x224` RGB normalized with `mean=(0.5, 0.5, 0.5)`, `std=(0.5, 0.5, 0.5)`.
  - **Critical Audit Catch:** Loading with default `ViTModel` (`add_pooling_layer=True`) leaves `pooler.dense.weight` and `pooler.dense.bias` **`MISSING` (randomly initialized)** in `google/vit-base-patch16-224`! Existing [`modules/l2/feature_extractor.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/modules/l2/feature_extractor.py#L177) uses `pooler_output` (passing through that random layer). Our trained `ViT`, `ViT+GRU`, and `ViT+LSTM` architectures will set `add_pooling_layer=False` and read **`outputs.last_hidden_state[:, 0]`** (`768-d` CLS token directly from pretrained weights, zero missing weights).
- **ResNet-18 (`torchvision.models.ResNet18_Weights.IMAGENET1K_V1`):**
  - Cached under `C:\Users\S-A-G-A-R\.cache\torch\hub\checkpoints\resnet18-f37072fd.pth` (`44.7 MB`). Total params: `11,689,512`, penultimate pooled dimension: `512-d`, standard ImageNet `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`.
- **No Unnecessary Weight Duplication:** Frozen variants save only trainable head/RNN weights (`~10 KB–250 KB`). Partial fine-tuned variants save only trainable submodules/deltas + config referencing cached backbones (`local_files_only=True`).

## 3. Existing Baselines, Hardware & UI Architecture

- **Hardware Constraints (`RTX 2060 Max-Q, 6.44 GB VRAM`):** Groups reach length `124` (`MATH-SESSION` G6). Backpropagating partially fine-tuned ViT-B/16 across a 124-frame sequence naively risks `> 6 GB` VRAM OOM. Mitigation: mixed precision (`torch.amp`) + frame mini-chunked `torch.utils.checkpoint` (`chunk=16`) across valid sequence frames, preserving exact full-sequence gradients.
- **Reusable Existing Baselines & Evaluators:**
  - `XGBoost`, `GRU`, `LSTM` 3-class LOSO baselines in [`loso_3cls_results.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/loso_3cls_results.csv) and [`budget_matched_results.csv`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/scratch/l2_supervised_pilot/budget_matched_results.csv).
  - Existing isolated pilot UI in [`modules/l2_supervised_pilot_lab.py`](file:///f:/THESIS/prototype%20for%20thesis/candidate%20frame%20selction%20lab/modules/l2_supervised_pilot_lab.py), easily extendable cleanly after validated training and artifact export under `scratch/l2_supervised_pilot/models/{cnn,vit,vit_gru,vit_lstm,cnn_gru,cnn_lstm}/`.
- **Internal Session-Level Validation Split (Zero Leakage):** For each held-out LOSO test session `S_test`, early stopping uses `S_val = 'matrix-sesson'` (`42` frames, `2F+3S`) if `S_test in {'MATH-SESSION', 'math_test_frames'}`, else `S_val = 'math_test_frames'` (`80` frames, `2F+3S`), keeping both `State` and `Final` present in validation while preserving sister-domain training sessions.

