# Upcoming Thesis & Engineering Roadmap

**Project:** *Mitigating Information Loss in Educational Videos Through Hierarchical Content-Aware Frame Selection*  
**Author:** Sagar Thapa (`MCA [025-3-3-05754-2022]`) | **Supervisor:** Gajendra Sharma | **Submission:** December 13, 2026  
**Active Architecture:** `original_frames/` → **L1** (`candidate_frames/`) → **L2: State-Frame Selection** (`state_keyframe/`) → **L3: Final-Keyframe Selection** (`final_keyframe/`)  
*(Crop-free, grouping-independent, no ViT/CNN in active L2/L3.)*

---

## Phase 1: Dataset Curation & Domain Cleanup
- [x] Finish manual curation (L1, L2, L3) across all sessions (21 reviewed sessions; `research_problem_defination` excluded due to 0 frames / no metadata).
- [x] Verify `Domain Type` (`Slides`, `Math`, `Coding`) for every session — fixed `math-derivation-using-limit` (`Slides` → `Math`) for a balanced `7/7/7` split.
- [x] Ensure enough sessions per domain (`7` each in `Slides`, `Math`, `Coding`) for 7-fold `StratifiedGroupKFold`.
- [x] Verify `Session Fully Reviewed` (`✅`) on all 21 finalized sessions.

## Phase 2: Feature Extraction & Structured Dataset Export
- [x] Implement lightweight, cache-backed `L2FeatureExtractor` / `L3FeatureExtractor` (`modules/features/{frame_cache,pairwise_utils,l2_extractor,l3_extractor}.py`).
- [x] Export datasets organized by **level** and **domain**:
  - `datasets/L2/{slides, math, coding, combined}.csv` (`4,512` rows, `1,106` states)
  - `datasets/L3/{slides, math, coding, combined}.csv` (`1,106` rows, `394` finals)
- [x] Run L2 & L3 feature-family ablations (`M0–M3` for L2, `F0–F3` for L3) using **7-fold `StratifiedGroupKFold`** (`reports/phase2_l2_ablation.csv`, `reports/phase2_l3_ablation.csv`).

## Phase 3: Offline Model Training & Cross-Domain Evaluation
- [x] Train & compare classical/ensemble models on `.csv` features (`ExtraTrees`, `XGBoost`, `LightGBM`, `RandomForest`, `DecisionTree`, `LogisticRegression`).
- [x] Train & compare sequential models on tabular session sequences (`torch 2.5.1+cu121`: `GRU`, `BiGRU`, `LSTM`, `BiLSTM`).
- [x] Evaluate **both**:
  1. Combined (7-fold `StratifiedGroupKFold`) vs. Domain-Specific (7-fold LOSO: `Slides`, `Math`, `Coding`).
  2. Standalone L2, Oracle L3 (GT State → L3), and **End-to-End (`L1 → L2 → L3`)** pipelines (`reports/phase3_benchmarks.csv`, `reports/phase3_e2e_metrics.json`).
- [x] Save best L2 & L3 models under `L2_models/` and `L3_models/`, and export metric tables & evaluation plots (`reports/plots/{l2,l3}_evaluation.png`).

## Phase 4: End-to-End Live Inference Mode & Session History (Streamlit)
- [x] Add top mode switcher in `app.py`: `🔬 Research Lab` ↔ `🎬 Live Inference`.
- [x] Build **Live Inference** UI (`modules/live_inference.py`): video upload/local path, configurable FPS extraction, L1/L2/L3 model & threshold selectors, slideshow grid, ZIP & multi-page PDF export, persistent Session History (`sessions/live_inference_history.json`).

## Phase 5: Thesis Documentation & Defense Slides (`gdocs` / `gslides`)
- [ ] Follow `documentation/documentation_style.md` strictly when finalizing Google Doc (`12XK3F19hDKMfLgceH2JtJU3clFwV2O2BBC6XfMiIGWo`).
- [ ] Replace all `[PLACEHOLDER]` sections with real L2/L3 metrics, tables, and supervisor designation.
- [ ] Insert architecture diagrams, UI screenshots, and evaluation plots via `gdocs` / Google Drive.
- [ ] Build defense presentation deck via `gslides` if needed.

