# Level 2 Research Redesign: Manual Keyframe Dataset, OCR Feature Engineering and Direct Temporal Selection

## IMPORTANT: AUDIT AND DESIGN ONLY

Do not modify, delete, retrain, refactor or replace any existing implementation.

I want to redesign Level 2 of my educational video keyframe selection thesis.

My new research direction is:

- Keep the existing trained L1 unique-frame selection model.
- Remove mandatory Level 2.1 grouping from the proposed new architecture.
- Retain manual keyframe selection/curation as the ground-truth annotation interface.
- Build a new supervised dataset from manually annotated L1 candidate frames.
- Engineer lightweight numerical features from candidate frames.
- Retain useful OCR-derived features.
- Remove CNN and ViT dependencies from the new Level 2.
- Compare traditional ML and temporal sequence models for direct keyframe/state-frame selection.

I need a detailed audit of the current codebase and a technically grounded redesign proposal.

---

# PART 1 — COMPLETE EXISTING FEATURE INVENTORY

Inspect all Level 2 feature extraction modules, training notebooks, training scripts, model implementations, benchmark reports and dataset-generation scripts.

Create a complete inventory of every feature currently extracted or calculated.

For each feature, report:

1. Exact feature column name.
2. Mathematical definition or calculation.
3. Input data required.
4. Whether it is calculated per frame or between consecutive frames.
5. Whether it uses OCR.
6. Whether it uses ViT/CNN.
7. Whether it depends on group IDs or group boundaries.
8. Whether it is used by grouping, keyframe selection, or both.
9. Whether it was used during actual model training.
10. Whether it contributes useful predictive information according to existing experiments.

Do not confuse a feature being calculated with a feature actually being used by a trained model.

Produce a complete feature dictionary.

# PART 2 — OCR FEATURE INVESTIGATION

I specifically want to retain and investigate these OCR features:

- `ocr_loss`
- `prev_tokens_added`
- `spatial_coverage_frac`

Investigate all other existing OCR-derived features.

Consider:

- OCR token count.
- OCR token count change.
- Token additions.
- Token disappearance/loss.
- Token retention ratio.
- OCR Jaccard similarity.
- OCR confidence mean and distribution.
- Number of OCR regions.
- Bounding-box area ratio.
- Spatial text coverage.
- Text distribution across image regions.
- Text layout changes.
- OCR region positioning.
- Text density.
- Changes in text distribution between consecutive frames.

These are candidate features, not mandatory features.

For each one:

- Explain its relevance to educational keyframe selection.
- Identify its computational cost.
- Identify whether it is already implemented.
- Identify whether it depends on grouping.
- Report its predictive contribution if measured.
- Identify potential weaknesses and failure cases.

Investigate which OCR features distinguish:
- Background frames.
- Meaningful intermediate instructional states.
- Final instructional states/keyframes.

Pay particular attention to coding and mathematics sessions.

I want to understand whether OCR helps detect meaningful progression, not merely textual changes.

# PART 3 — GROUPING VS KEYFRAME FEATURE SEPARATION

This is extremely important.

Separate every existing feature into:

A. Features useful only for grouping related frames.

B. Features useful for keyframe/state-frame selection.

C. Features useful for both tasks.

D. Features that depend on group-relative information and cannot be used directly after removing grouping.

E. Features that are expensive or unnecessary.

Identify which grouping-specific features can be removed from the new Level 2 dataset.

Examples to investigate include:

- `is_group_start`
- `rel_pos_in_group`
- `group_len_offline`
- `frames_remaining_in_group`
- `vit_dist_from_group_start`
- `vit_min_dist_prev_in_group`
- `has_next_in_group`
- `causal_pos_idx`
- `causal_elapsed_sec`

Do not assume these examples are exhaustive.

I want a feature set specifically designed for direct chronological keyframe selection, not repurposed grouping features.

# PART 4 — LIGHTWEIGHT FEATURE ENGINEERING

Investigate a new feature extraction architecture that does not require CNN or ViT.

Consider these feature families:

## A. Structural visual features
- SSIM.
- Structural difference.
- Pixel difference.
- Edge density.
- Edge distribution.
- Image sharpness.
- Laplacian variance.
- Color histogram differences.
- Luminance changes.
- Perceptual hash distance.

## B. OCR features
- OCR text additions.
- OCR text loss.
- Token retention.
- Token count changes.
- Text spatial coverage.
- Text region count.
- Bounding-box area.
- Text layout changes.

## C. Temporal features
- Time since previous candidate frame.
- Previous-frame dwell duration.
- Time differences.
- Change persistence across nearby frames.
- Consecutive structural changes.
- Local temporal stability.

## D. Spatial/layout features
- Text occupancy in a spatial grid.
- Edge occupancy in a spatial grid.
- Distribution of visual content.
- Localized versus global changes.
- Layout consistency.

For each proposed feature, explain:

- What it measures.
- Its calculation.
- CPU computational cost.
- Whether it needs OCR.
- Whether it requires a previous or future frame.
- Whether it is causal or offline.
- Its suitability for coding, math, slides, handwriting and motion graphics.

Recommend a compact, nonredundant feature set.

Avoid feature explosion. I want informative features, not hundreds of correlated columns.

# PART 5 — MANUAL KEYFRAME CURATION MODULE

Inspect the existing manual keyframe curator.

I want to retain this module as my human annotation interface.

Investigate whether it currently:

- Loads all L1 candidate frames.
- Requires grouping outputs.
- Displays candidate frames chronologically.
- Allows selection of keyframes.
- Supports intermediate state-frame annotation.
- Stores timestamps, frame IDs and session information.
- Saves annotation history.
- Exports ground-truth labels.

I want to manually annotate all candidate frames without depending on Level 2.1 grouping.

Propose how to preserve the existing interface while making the new annotation workflow independent of grouping.

Do not change the module.

## Annotation schema

Investigate a consistent classification schema.

Current labels include:

- Background.
- State.
- Final.

Determine whether these labels should be retained or refined.

Explain how to label:
- Meaningful intermediate mathematical derivations.
- New coding states.
- Terminal execution and output.
- Slide transitions.
- Diagram progression.
- Motion-graphic transitions.
- Final explanatory states.

Do not assume every group or video requires exactly one keyframe.

# PART 6 — BUILDING THE NEW SUPERVISED DATASET

I want to create a new Level 2 dataset using manually selected keyframes.

Explain the correct data-generation process.

Important distinction:

**Feature extraction must run on ALL L1 candidate frames. Manual annotations supply their labels.**

The resulting dataset should contain:

- Session/video ID.
- Frame ID.
- Timestamp.
- Chronological position.
- Domain/visual-format metadata.
- Manual ground-truth label.
- Engineered feature columns.
- OCR-derived features.
- Previous-frame relationships.
- Feature extraction version.
- Annotation provenance.

Propose a reproducible CSV or Parquet dataset schema.

Explain how to:
1. Annotate candidate frames.
2. Export labels.
3. Extract features from all candidate frames.
4. Join features with annotations.
5. Validate missing values and incorrect labels.
6. Prevent data leakage.
7. Split training and testing by independent video/session.
8. Expand the dataset as additional sessions are annotated.

Investigate whether the current manual curator already supports this workflow.

# PART 7 — NEW LEVEL 2 MODEL EXPERIMENTS

I want to remove CNN and ViT from the new Level 2.

Compare the following models:

## Traditional ML
- XGBoost.
- LightGBM.
- CatBoost.
- Random Forest.
- Extra Trees.
- HistGradientBoosting.
- SVM, if appropriate.

## Temporal deep learning without CNN/ViT
- GRU.
- BiGRU.
- LSTM.
- BiLSTM.
- Temporal Convolutional Network (TCN).

All these models should use engineered numerical features rather than raw image embeddings.

Investigate:

- Which models support frame-level classification.
- Which models can exploit temporal relationships.
- Which models work with small datasets.
- Which models are computationally efficient on CPU.
- Which models need sequence windows.
- Which models need padding or hidden-state resets.
- Which models are suitable for offline keyframe selection.
- Which models can support causal/online selection.

Recommend a practical experiment matrix.

Do not train anything.

# PART 8 — FEATURE IMPORTANCE AND ABLATION

Design experiments to establish which features actually contribute to keyframe selection.

I want:

1. All-feature baseline.
2. OCR-only features.
3. Structural-visual-only features.
4. Temporal-only features.
5. OCR + structural features.
6. OCR + structural + temporal features.
7. Full feature set versus reduced feature set.

Use appropriate feature importance methods:

- XGBoost gain/cover.
- Permutation importance.
- SHAP, where appropriate.
- Feature ablation.
- Correlation analysis.

For GRU/LSTM/TCN, investigate suitable feature ablation methods.

Report performance separately for:
- Slides.
- Coding.
- Mathematics.
- Linear algebra.
- Handwriting.
- Motion graphics, when data becomes available.

Use session-level holdout/LOSO evaluation, not random frame splits.

# PART 9 — CURRENT MODEL AND COMPUTATIONAL AUDIT

Investigate the current GRU/LSTM/XGBoost implementation.

Identify:

- Actual training scripts.
- Actual trained checkpoints.
- Feature dimensions.
- Labels.
- Training split.
- Inference dependencies.
- Grouping dependencies.
- OCR dependencies.
- ViT dependencies.
- Measured inference times.
- Model loading costs.

Verify the provenance of all previously reported benchmark results.

Do not treat an unexecuted notebook as proof that a model was trained.

# PART 10 — FINAL REDESIGN PROPOSAL

Propose the simplest defensible new Level 2 architecture:

L1 — Existing trained unique-frame selector.

Feature extraction — Lightweight structural, OCR and temporal features.

Manual annotation — Ground-truth keyframe/state-frame labels.

Dataset construction — Features from every candidate frame joined with manual labels.

L2 — XGBoost / GRU / LSTM / TCN comparison.

L3 — Region detection using YOLO or RT-DETR.

L4 — OCR, math, table, code, diagram and image extraction.

The new L2 must not require mandatory grouping or CNN/ViT embeddings.

However, retain any lightweight OCR features proven to help keyframe selection.

---

# REQUIRED DELIVERABLE

Produce:

1. Complete existing feature inventory.
2. OCR feature analysis.
3. Grouping-versus-keyframe feature classification.
4. Recommended lightweight feature set.
5. Manual curator dependency audit.
6. New dataset schema.
7. Annotation and dataset-building workflow.
8. Model comparison matrix.
9. Feature importance and ablation plan.
10. Computational cost comparison.
11. Migration risks.
12. Proposed new Level 2 architecture.

For every important finding, cite actual file paths, function names, notebook cells, feature columns and benchmark evidence.

Clearly distinguish:
- Already implemented.
- Already tested.
- Proposed but untested.
- Unsupported assumptions.

**Do not modify existing code, delete grouping, retrain models or alter frozen baselines. This is a research and architecture audit only.**