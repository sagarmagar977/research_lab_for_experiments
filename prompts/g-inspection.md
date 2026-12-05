# Level 2 Architecture Audit: Grouping Dependencies, Keyframe Selection, Model Training and Lightweight Feature Engineering

## Objective

I am considering redesigning my thesis pipeline to remove mandatory frame grouping from Level 2 and retain only direct keyframe and instructional state-frame selection.

Before making any code changes, I need a comprehensive technical audit of the current implementation.

**IMPORTANT: AUDIT ONLY. DO NOT MODIFY, DELETE, REFACTOR, RETRAIN OR REPLACE ANYTHING.**

I need to understand the existing architecture and its dependencies before deciding what to change.

## 1. Current Level 2 architecture

Inspect the complete Level 2 implementation and explain its actual execution flow.

Identify:

- All Level 2 modules, scripts, classes and functions.
- How Level 2.1 grouping works.
- How Level 2.2 keyframe selection works.
- Whether keyframe selection depends on grouping results.
- Whether GRU, BiGRU, LSTM, BiLSTM, XGBoost or other models are used.
- Which models are used during training versus inference.
- The exact inference entry points.
- Every intermediate file, cache, feature file and metadata dependency.

Provide the actual execution sequence from L1 output to final keyframe output.

## 2. Grouping dependency audit

I want to investigate removing Level 2.1 grouping entirely.

Determine:

1. Which functions perform grouping?
2. Which functions consume grouping outputs?
3. Does the keyframe selection model require group IDs?
4. Does it require group boundaries, group-level statistics or group-level normalization?
5. Does it process chronological candidate frames directly?
6. Can it operate on the L1 candidate-frame sequence without grouping?
7. What would break if grouping were bypassed?
8. Can keyframe selection run directly on all L1 candidate frames?

Identify every dependency that would need to be changed if grouping were removed.

Do not assume grouping is unnecessary just because it appears to be a separate stage.

## 3. GRU/LSTM/XGBoost training investigation

For every trained Level 2 model, document:

- Architecture and model type.
- Input feature names.
- Input tensor dimensions and shapes.
- Number of input frames per sequence/window.
- Sequence ordering and padding strategy.
- Target labels and their meanings.
- Whether labels represent keyframe, state frame, background or other classes.
- Loss function.
- Optimizer and learning rate.
- Training/validation/test split strategy.
- Whether the split is video-level or frame-level.
- Training data and annotation sources.
- Model checkpoint location.
- Training script and inference script.
- Any preprocessing or normalization applied.

For GRU/LSTM specifically, explain exactly what is learned:

- Are the models learning temporal relationships?
- Are they learning from engineered features?
- Are they using ViT embeddings?
- Are they using OCR-derived features?
- Are they dependent on group information?
- Are they learning from raw images or numerical feature sequences?

I need the actual implementation details, not assumptions based on model names.

## 4. ViT, CNN and OCR dependency investigation

I want to reduce computational overhead.

Inspect every use of:

- ViT-B/16 and other ViT models.
- CNN models or image encoders.
- OCR engines.
- SSIM and image similarity calculations.
- Image embeddings and PCA.
- Any other pretrained visual models.

For each one, identify:

- Which Level uses it.
- Whether it is used during training, inference or both.
- Whether it is necessary for grouping.
- Whether it is necessary for keyframe classification.
- Whether its output is stored in a cache.
- Approximate computational cost and CPU/GPU requirements, where measurable.

**Proposed direction:** No ViT, CNN or OCR processing before L2 keyframe selection unless the audit establishes that a particular lightweight feature is essential.

OCR and detailed visual content extraction should happen after L2, on selected keyframes.

## 5. Investigate lightweight Level 2 feature engineering

I want L2 to select keyframes directly from L1 candidate frames using lightweight numerical features extracted from the frames.

Investigate which features can be calculated without running ViT, CNN or OCR.

Consider:

- SSIM and image differences.
- Pixel-level changes.
- Color histograms.
- Edge density and edge distribution.
- Image sharpness and quality.
- Structural changes.
- Layout and spatial distribution.
- Frame-to-frame visual changes.
- Temporal position and duration.
- Simple perceptual hashes.

Do not assume all these features are useful.

For each candidate feature, explain:

1. What information it captures.
2. Its computational cost.
3. Whether it can be calculated on CPU efficiently.
4. Whether it is suitable for keyframe/state-frame selection.
5. Whether it can distinguish meaningful instructional progression from decorative or insignificant changes.

Recommend a practical feature set for our existing dataset.

Also investigate whether the current GRU/LSTM architecture can be retrained using a lightweight engineered-feature vector instead of ViT embeddings.

Do not retrain anything.

## 6. Proposed simplified architecture

Evaluate this proposed architecture:

L1 — Existing trained unique-frame selection model.

L2 — Direct chronological keyframe and instructional state-frame selection using GRU/LSTM or XGBoost with lightweight engineered features.

L3 — Region detection on selected keyframes using YOLO/RT-DETR.

L4 — Content extraction using OCR, mathematical recognition, table extraction, code extraction, diagram analysis and other specialized tools.

L5 — Structured representation of extracted content.

L6 — Audio transcription and audiovisual alignment.

L7 — Knowledge generation and educational note rendering.

The critical change is:

**L1 → L2 direct keyframe/state-frame selection, without mandatory grouping.**

Evaluate whether this architecture is technically feasible with the current codebase.

## 7. Current performance and system bottlenecks

Report:

- Current best Level 2 model.
- Its training and unseen-video evaluation performance.
- Current inference time.
- Time spent on grouping.
- Time spent on feature extraction.
- Time spent on ViT/CNN.
- Time spent on OCR.
- Peak RAM usage and GPU usage, if available.
- Which operations cause the greatest CPU load.
- Whether inference is unnecessarily repeating feature extraction or model loading.

Separate measured results from estimates.

## 8. Final recommendations

Give me a clear technical report answering:

A. Can we remove Level 2.1 grouping completely from the new architecture?

B. Can the existing Level 2 keyframe-selection models work directly on chronological L1 candidate frames?

C. Which trained models can be reused, and which would require retraining because their input features or sequence structure depend on grouping?

D. Can we replace expensive ViT/CNN features with lightweight engineered features?

E. Which features should we calculate directly from frames before keyframe selection?

F. Can OCR and detailed content extraction safely be moved entirely after L2?

G. What is the simplest architecture that preserves keyframe and intermediate instructional state selection?

H. What exact code dependencies would need modification to implement this architecture later?

I. What experiments should we run to verify that removing grouping does not reduce keyframe selection quality?

## Expected deliverable

Produce a technical audit with:

1. Current architecture diagram.
2. Current training and inference flow.
3. Model-by-model feature and label breakdown.
4. Grouping dependency map.
5. Computational bottleneck analysis.
6. Lightweight feature engineering recommendations.
7. Proposed simplified architecture.
8. Migration risks and required changes.
9. Reuse-versus-retrain recommendations.

For every important finding, provide actual file paths, function names, class names and relevant code references.

**Do not change the existing implementation. Do not assume the proposed architecture is correct. Identify problems and challenge the proposal wherever necessary.**