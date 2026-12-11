# Upcoming Thesis & Engineering Roadmap

**Project:** *Mitigating Information Loss in Educational Videos Through Hierarchical Content-Aware Frame Selection*  
**Author:** Sagar Thapa (`MCA [025-3-3-05754-2022]`) | **Supervisor:** Gajendra Sharma | **Submission:** December 13, 2026  
**Active Architecture:** `original_frames/` → **L1** (`v3_candidate_frames/`) → **L2: State-Frame Selection** (`level2/state_keyframe/`) → **L3: Final-Keyframe Selection** (`level2/final_keyframe/`)  
*(Crop-free, grouping-independent, no ViT/CNN in active L2/L3.)*

---

## Phase 1: Dataset Curation & Domain Cleanup
- [ ] Finish manual curation (L1, L2, L3) across all sessions, including `research_methodology`, `research_problem_defination`, and `math_test_frames` (or explicitly mark excluded).
- [ ] Verify `Domain Type` (`Slides`, `Math`, `Coding`) for every session in Level 2/3 UI — especially `cpp_class_objects_brocode`, `math - fator of polynomials`, `math-instantenous_rate_of_change`, `cylinder_tank`.
- [ ] Ensure enough sessions per domain (target $\ge 3$–$5$ each in `Slides`, `Math`, `Coding`) for clean `StratifiedGroupKFold`.
- [ ] Verify `Session Fully Reviewed` (`✅`) on all finalized sessions in L1, L2, & L3.

## Phase 2: Feature Extraction & Structured Dataset Export
- [ ] Implement lightweight, cache-backed `L2FeatureExtractor` / `L3FeatureExtractor` (precomputing single-frame artifacts once per frame; parsing frame IDs strictly from `frame_filename`).
- [ ] Export datasets organized by **level** and **domain**:
  - `datasets/L1/{slides, math, coding, combined}.csv`
  - `datasets/L2/{slides, math, coding, combined}.csv`
  - `datasets/L3/{slides, math, coding, combined}.csv`
- [ ] Run L2 & L3 feature-family ablations (`M0–M4` for L2, `F0–F4` for L3) using **session-level `StratifiedGroupKFold`** (grouped by `session_id`, stratified by `domain`, zero frame leakage) + truncated-clip stress tests.

## Phase 3: Offline Model Training & Cross-Domain Evaluation
- [ ] Train & compare classical/ensemble models on `.csv` features:
  - `ExtraTrees`, `XGBoost`, `LightGBM`, `RandomForest`, `DecisionTree`, `LogisticRegression`
- [ ] Train & compare sequential models on tabular session sequences (`torch 2.5.1+cu121`):
  - `GRU`, `BiGRU`, `LSTM`, `BiLSTM`
- [ ] Evaluate **both**:
  1. Combined (all-domain) vs. Domain-Specific models (`Slides`, `Math`, `Coding`).
  2. Standalone L2, Oracle L3 (GT State → L3), and **End-to-End (`L1 → L2 → L3`)** pipelines.
- [ ] Save best L2 & L3 models under `L2_models/` and `L3_models/`, and export metric tables, confusion matrices, ROC/PR curves, and ablation charts (to upload to Google Drive / Docs).

## Phase 4: End-to-End Live Inference Mode & Session History (Streamlit)
- [ ] Add top mode switcher in `app.py`: `🔬 Research Lab` ↔ `🎬 Live Inference`.
- [ ] Build **Live Inference** UI:
  - Video upload / local video path + configurable frame extraction (`1 FPS`, `2 FPS`, etc. via `cv2.VideoCapture`).
  - Model selector per stage (`L1 Model`, `L2 Model`, `L3 Model`) + threshold controls.
  - Automated end-to-end execution: `Video → raw frames → L1 → L2 → L3 → final_keyframe/`.
  - Slideshow preview + ZIP / multi-page PDF export.
  - Persistent **Session History** (`video_name`, `fps`, `models_used`, stage counts, timestamps) to revisit any past run anytime.

## Phase 5: Thesis Documentation & Defense Slides (`gdocs` / `gslides`)
- [ ] Follow `documentation/documentation_style.md` strictly when finalizing Google Doc (`12XK3F19hDKMfLgceH2JtJU3clFwV2O2BBC6XfMiIGWo`).
- [ ] Replace all `[PLACEHOLDER]` sections with real L2/L3 metrics, tables, and supervisor designation.
- [ ] Insert architecture diagrams, UI screenshots, and evaluation plots via `gdocs` / Google Drive.
- [ ] Build defense presentation deck via `gslides` if needed.

