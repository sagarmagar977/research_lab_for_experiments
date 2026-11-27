# Supervised L2.2 Pilot — Test Whether GRU/LSTM Can Learn Human Keyframe Annotations

## Objective

Investigate whether supervised machine learning can learn the human-annotated keyframe-selection decisions in our existing Level 2.2 dataset.

**The immediate objective is learning capacity, not generalization.**

We currently have:
- 1,264 frames across 7 annotated sessions.
- 62 existing A2 temporal groups.
- 126 annotated keyframes: 70 `final` and 56 `state`.
- 1,138 non-keyframes.

I am willing to accept overfitting in this pilot. I first want to know whether a model can fit the existing human annotations. Generalization to unseen videos will be a later research stage after expanding the dataset.

## 1. Protect the existing system

This is an isolated research experiment.

- Do NOT modify L1.
- Do NOT modify L2.1 grouping or its outputs.
- Do NOT modify frozen L2.2 methods A–E2 or F.
- Do NOT change ground-truth annotations.
- Do NOT replace existing production pipeline logic.
- Do NOT overwrite existing experiment results.
- Create separate experimental scripts, configurations, logs, checkpoints, and reports.

Use the exact same 1,264-frame A2 universe and existing 62 groups.

## 2. Inspect the data before training

Inspect the existing feature caches, annotations, sequence ordering, and feature-extraction code.

Verify:
- Every annotated frame maps to the correct frame and A2 group.
- All groups are in chronological order.
- Feature dimensions and missing values.
- Whether features are already normalized.
- Whether any features contain ground-truth information or annotation leakage.
- Whether the same frame appears more than once.

Important annotation issue from the previous audit:

The annotation definition says one `final` per group, but some groups contain multiple `final` labels, and one group contains zero `final` labels.

Do not correct these labels. Preserve the original annotations and report these inconsistencies.

## 3. Define the learning targets

Run two related prediction tasks.

**Task A — Binary keyframe selection**

- `1`: Human-annotated keyframe (`final` or `state`).
- `0`: Non-keyframe.

This is the primary task.

**Task B — Three-class prediction**

- `0`: Non-keyframe.
- `1`: State keyframe.
- `2`: Final keyframe.

This is a secondary task to investigate whether the model can learn the distinction between intermediate milestones and terminal instructional frames.

Do not assume that `final` always means the last frame in a group. Use the actual annotations.

## 4. Build three supervised baselines

Implement and compare:

### Model 1 — XGBoost

A frame-level supervised baseline using the available frame features.

It does not need to model sequence relationships. Its purpose is to establish whether the current features contain enough information to learn the annotations without a recurrent model.

### Model 2 — Small GRU

A lightweight recurrent model that receives chronological frame-feature sequences from each existing A2 group.

### Model 3 — Small LSTM

A lightweight LSTM using the same input features and group sequences.

For GRU and LSTM:
- Preserve chronological ordering.
- Treat each A2 group as its own sequence.
- Support variable-length sequences through padding and masking or packed sequences.
- Never allow padded frames to contribute to the loss.
- Do not merge unrelated groups into one sequence.
- Keep model sizes small because the dataset is small.

Use the same underlying input features for a fair comparison wherever possible.

## 5. Feature engineering and leakage prevention

Inspect the available cached features before selecting inputs.

Potential inputs include:
- OCR token and text-change features.
- OCR containment and similarity.
- SSIM and visual-change features.
- ViT embeddings or similarity-derived features.
- Frame-quality features.
- Temporal dwell information (`dt_next`).
- Other existing frame-level or transition-level features that are genuinely available at selection time.

Important restrictions:

- Do not use filenames, session names, group IDs, annotation positions, or ground-truth labels as model inputs.
- Do not use manually selected keyframe identities as features.
- Do not introduce future information without explicitly identifying it as an offline-only experiment.
- Clearly distinguish causal features from retrospective features.
- Fit preprocessing and normalization consistently.
- Handle missing values explicitly.

Do not blindly feed all 768 ViT dimensions into the recurrent model without considering dimensionality, overfitting, and the small dataset. Compare a compact feature representation against a richer representation if practical.

## 6. Primary experiment: Can the models learn the training annotations?

Train on all seven annotated sessions.

For this first experiment, evaluate predictions on the same data used for training.

This is intentionally an in-sample memorization test.

I want to see:
- Training loss over epochs.
- Training accuracy.
- Precision, recall, and F1.
- Binary keyframe recall.
- Final-frame recall.
- State-frame recall.
- Confusion matrix.
- Predicted versus actual keyframe counts.
- Per-session and per-domain performance.
- Whether the model learns all groups or only certain domains.

For the three-class experiment, report performance separately for `state` and `final`.

Use appropriate class weighting or sampling to address the severe class imbalance. Do not artificially inflate results by evaluating only balanced samples.

Do not use training accuracy alone. Include precision and recall because predicting every frame as a keyframe would otherwise produce misleading results.

## 7. Investigate whether sequence learning helps

Compare:
- XGBoost frame-level predictions.
- GRU sequence predictions.
- LSTM sequence predictions.

Determine whether GRU/LSTM actually benefit from chronological context.

Inspect examples where:
- The model selects a human-annotated intermediate mathematical state.
- The model selects a completed equation or derivation.
- The model selects a meaningful coding milestone.
- The model misses a human-selected keyframe.
- The model selects a temporary popup or irrelevant visual change.

Show representative frame-level predictions with their actual labels and group positions.

## 8. Secondary experiment: Generalization diagnostic

After completing the training-set experiment, run leave-one-session-out validation if technically feasible.

Hold out one entire session at a time.

Do not split individual frames randomly across training and validation. That would cause severe temporal and visual leakage.

Report this separately from the training-set learning-capacity results.

Poor leave-one-session-out performance must not be treated as proof that the model cannot learn the current annotations. It measures a different objective: generalization to unseen sessions.

## 9. Fair comparison with existing L2.2

Keep the frozen A–E2 results unchanged.

Compare the supervised models with the existing baseline using:
- The same 1,264-frame universe.
- The same 126 ground-truth keyframes.
- Keyframe precision, recall, and F1.
- Matched selection budgets, especially K=126 and K=254.
- Per-domain and role-specific results.

For the supervised models, explain how scores are converted into selected keyframes at a matched budget. Do not compare threshold-based results with budget-constrained results as if they were equivalent.

## 10. Final report

Create a report named:

`l2_supervised_learning_capacity_pilot.md`

Include:

1. Dataset and annotation verification.
2. Feature list and dimensionality.
3. Model architectures and parameter counts.
4. Training configurations.
5. Training curves.
6. In-sample results for XGBoost, GRU, and LSTM.
7. Binary and three-class results.
8. Per-domain and per-role breakdowns.
9. Representative successful and failed predictions.
10. Leave-one-session-out results, clearly separated.
11. Comparison with frozen L2.2.
12. Whether the models successfully learned the human annotations.
13. What they appear to be learning.
14. Limitations and recommended next experiment.

## Final instruction

Do not prematurely conclude that supervised sequence learning is unsuitable because the dataset is small.

First establish whether the models can learn the existing annotations.

If they cannot fit the training data, investigate feature quality, target formulation, optimization, architecture, and annotation consistency.

If they fit the training data but fail on unseen sessions, document that distinction. That would justify collecting more annotated educational-video sessions and testing generalization again.

Stop after completing the pilot and report. Do not integrate the experimental model into the production pipeline or modify the frozen baseline.