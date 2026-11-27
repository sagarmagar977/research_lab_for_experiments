# Level 2.2 — Feature Engineering Research (Evidence-First)

## 1. Existing Feature Audit
An inspection of the feature extraction pipeline (`modules/l2/feature_extractor.py`) and cached data (`features_cache.json`) reveals the current set of computed features.

### Existing Features
**Frame-Level (Absolute Content):**
* `timestamp_sec`: Temporal position.
* `tokens`, `full_text`: Raw extracted OCR text.
* `bboxes`: Normalized spatial coordinates for detected text.
* `num_tokens`, `num_boxes`: Absolute counts of information units.
* `quality_score` (from `quality_cache.json`): Base frame visual fidelity.
* `vit_embedding`: 768-d unit-normalized structural feature.

**Pairwise / Transition (Content Change between Consecutive Frames):**
* `delta_time_sec`: Time elapsed.
* `d_ocr_jaccard`: Symmetric lexical distance.
* `ocr_preservation` & `ocr_loss`: Asymmetric text containment (how much of frame A is preserved in frame B).
* `d_layout_iou`: Symmetric bounding box intersection distance.
* `layout_preservation` & `layout_loss`: Asymmetric layout containment.
* `d_ssim`: Structural similarity distance.
* `d_vit_cosine`: Cosine distance of ViT embeddings.

**Weaknesses Identified:**
* The features are highly localized to consecutive frames ($F_{i-1} \rightarrow F_i$).
* There are no group-relative features (e.g., "is this the densest frame in the pedagogical stage?").
* High redundancy between Jaccard metrics and asymmetric loss metrics.

## 2. Proposed Feature Definitions and Equations
Based on the audit, we investigate the following easily-computable feature candidates from existing data:

### A. OCR Content Structure
* **Token Gain (`token_gain`)**: Measures strictly new information added.
  $TokenGain = \max(0, Tokens(F_{i}) - Tokens(F_{i-1}))$

### B. Group-Relative Features
* **Relative Token Density (`rel_tokens`)**: A frame's unique contribution relative to the peak information density of its group.
  $RelTokens = \frac{Tokens(F_i)}{\max_{F \in G} Tokens(F)}$

## 3. Data Availability and Extraction Cost
* **Availability**: All required raw data (`tokens`, `bboxes`, `group_id`) is perfectly preserved in the existing `features_cache.json` and `grouping_runs.json`.
* **Cost**: Computing `rel_tokens` and `token_gain` involves simple arithmetic operations over small arrays. It requires $O(N)$ passes per group and incurs virtually zero inference overhead.

## 4. GT-versus-non-GT Diagnostic Results
Using the four primary GT-annotated sessions (`CODING_SESSION`, `linear_algebra_session`, `MATH-SESSION`, `matrix-sesson`), we calculated the empirical distributions of existing and proposed features for Ground Truth (GT) keyframes ($N=84$) versus Non-GT candidates ($N=831$).

| Feature | GT Mean ± Std | Non-GT Mean ± Std | GT Overlap with Non-GT Mean |
|---------|---------------|-------------------|-----------------------------|
| `rel_tokens` | **0.647 ± 0.253** | 0.521 ± 0.269 | **27.4%** (Best Separation) |
| `d_ssim` | 0.040 ± 0.056 | 0.018 ± 0.033 | 48.2% |
| `num_tokens`| 27.40 ± 22.95 | 24.84 ± 23.98 | 57.1% |
| `d_ocr_jaccard`| 0.382 ± 0.287 | 0.335 ± 0.277 | 57.8% |
| `d_layout_iou` | 0.220 ± 0.222 | 0.171 ± 0.221 | 59.0% |
| `ocr_loss` | 0.274 ± 0.289 | 0.214 ± 0.255 | 60.2% |
| `ocr_preservation`| 0.726 ± 0.289 | 0.786 ± 0.255 | 60.2% |
| `token_gain` | 2.181 ± 5.285 | 1.787 ± 4.940 | 71.1% |

**Key Findings:**
* `rel_tokens` shows the highest discriminatory power. GT frames are statistically significantly denser relative to their group max than non-GT frames.
* `d_ssim` indicates that GT frames often immediately follow a much larger structural shift than standard transition frames (mean 0.040 vs 0.018).

## 5. Per-Session Generalization Analysis
The behavior of our strongest feature (`rel_tokens`) differs drastically based on the pedagogical domain:

* **`CODING_SESSION`**: GT Mean `0.90`. Coding is highly monotonic; the culmination frame contains nearly all the code taught in the group.
* **`linear_algebra_session`**: GT Mean `0.78`. Mostly monotonic, but with some partial board erasures.
* **`MATH-SESSION` / `matrix-sesson`**: GT Mean `0.59` to `0.61`. Math instruction is highly destructive. Instructors erase dense scratch work (e.g., factor trees) to write a single, simplified answer.

*Conclusion:* Assuming "max tokens = best frame" is a fatal error for Math sessions.

## 6. Ablation or Redundancy Analysis (Descriptive)
A correlation matrix over the features reveals significant redundancies:
* `ocr_loss` and `ocr_preservation` are perfectly inversely correlated ($r = -1.00$).
* `d_ocr_jaccard` is highly redundant with both `ocr_loss` ($r = 0.93$) and `ocr_preservation` ($r = -0.93$). We only need one of these metrics.
* `d_layout_iou` correlates moderately with `d_ssim` ($r = 0.51$).
* `rel_tokens` correlates positively with absolute `num_tokens` ($r = 0.53$), but offers much better normalization across diverse group sizes.

## 7. Representative Examples and Counterexamples
* **True Positive Pattern (Coding)**: A frame has `rel_tokens = 1.0` and `d_ssim = 0.01`. It is correctly identified as a GT frame because it is the stable culmination of an additive process.
* **False Positive Pattern (Math)**: A frame has `rel_tokens = 1.0` (peak density) but is a non-GT frame. It represents a messy board full of intermediate scratch work right before the instructor erases it.
* **False Negative Pattern (Math)**: A GT keyframe representing a final simplified mathematical answer has a low `rel_tokens = 0.35` because it follows a massive erasure (`ocr_loss = 0.90`).

## 8. Ranked Shortlist of Promising Features
Based on empirical evidence:
1. **`rel_tokens`**: Best overall separator, heavily penalizing sparse transition frames.
2. **`d_ssim`**: Strong localized signal for significant structural changes before a culmination frame.
3. **`ocr_loss`**: Captures destructive transitions. Crucial for identifying the boundaries of scratch-work erasures in Math.

## 9. Limitations and Unresolved Questions
* **Non-Causality of `rel_tokens`**: Calculating the maximum token density requires knowing the future states of the group. If the selector must operate online/streaming, this must be adjusted to a rolling `max_seen_so_far`.
* **Math Erasure Ambiguity**: We currently cannot easily differentiate between a pedagogical erasure (making room for the final answer) and a mistake being erased.

## 10. Recommended Next Experiment
We should test an algorithm that uses an adaptive thresholding mechanism based on domain type (Destructive vs. Monotonic). Specifically, test if triggering a "State Keyframe" save whenever `ocr_loss` exceeds a high threshold (e.g., $>0.60$) successfully captures the lost scratch work in Math sessions, while relying on `rel_tokens` to capture the final culmination state.
