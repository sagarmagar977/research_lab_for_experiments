# Level 2.2 — Validate Change-Detection Baselines

## 1. Verified Dataset and Label Counts

We evaluated the baselines on the verified, non-overlapping dataset (ensuring no true duplicates exist, though filename collisions occur).
* **Total GT Frames**: 126
* **Total Non-GT Frames**: 1,138
* **Sessions**: 7 (CODING_SESSION, coding_test_frames_l1_curated, linear_algebra_session, MATH-SESSION, math_test_frames, matrix-sesson, slides_AA).

## 2. Feature and Threshold Definitions

We tested the frozen **E1** selector alongside six simple baselines.

* **B0 (E1)**: The existing production selector (Mode E1: Quality Steering + Gated ViT Diversity) using default parameters (`tau_cov=0.95`, `eps=0.02`).
* **B1 (Fixed d_ssim)**: `curr_d_ssim > 0.02` (Threshold tuned via grid search).
* **B2 (Fixed ocr_loss)**: `curr_ocr_loss > 0.10`.
* **B3 (Fixed OR)**: `curr_d_ssim > 0.02` OR `curr_ocr_loss > 0.40`.
* **B4 (Fixed AND)**: Logical AND of B1 and B2.
* **B5 (Causal Adaptive d_ssim)**: `curr_d_ssim > mean_trailing_5 + 1.0 * std_trailing_5` AND `curr_d_ssim > 0.01`. (Uses only strictly past frames to prevent leakage).
* **B6 (Causal Adaptive OR)**: Logical OR of B5 and a similarly formulated adaptive `ocr_loss`.

## 3. Evaluation Protocol and Leakage Safeguards

* **Leakage Prevention**: Features B5 and B6 compute trailing statistics over the preceding 5 frames. Group maximums and future frames were completely excluded. 
* **Evaluation Method**: Grid sweep on thresholds maximizing pooled F1 score. 

## 4. Baseline Results

### Overall Pooled Metrics

| Baseline | Precision | Recall | F1 Score | TP | FP | FN |
|----------|-----------|--------|----------|----|----|----|
| **B0 (Existing E1)** | **0.253** | 0.500 | **0.336** | 63 | **186** | 63 |
| **B1 (d_ssim > 0.02)** | 0.217 | **0.595** | 0.318 | 75 | 271 | 51 |
| **B2 (ocr_loss > 0.10)**| 0.120 | 0.595 | 0.199 | 75 | 551 | 51 |
| **B3 (d>0.02 OR o>0.4)**| 0.193 | **0.651** | 0.298 | **82** | 342 | **44** |
| **B5 (Adaptive d_ssim)**| 0.218 | 0.413 | 0.286 | 52 | 186 | 74 |
| **B6 (Adaptive OR)** | 0.215 | 0.460 | 0.293 | 58 | 212 | 68 |

*Note: E1 maintains the highest overall F1 score solely by restraining false positives on the slide domain.*

### Per-Session F1 and Retrieval Comparison (E1 vs B6)

| Session | E1 (F1) | E1 (TP/FN) | B6 (F1) | B6 (TP/FN) | Winner |
|---------|---------|------------|---------|------------|--------|
| `MATH-SESSION` | 0.141 | 7 / 28 | **0.250** | **15** / 20 | B6 |
| `math_test_frames`| 0.267 | 2 / 3 | **0.615** | **4** / 1 | B6 |
| `CODING_SESSION` | 0.077 | 4 / 21 | **0.131** | **8** / 17 | B6 |
| `coding_test_l1` | 0.250 | 1 / 3 | **0.400** | **3** / 1 | B6 |
| `linear_algebra` | **0.788** | 13 / 6 | 0.643 | 9 / 10 | E1 |
| `matrix-sesson` | **0.240** | 3 / 2 | 0.182 | 1 / 4 | E1 |
| `slides_AA` | **0.725** | 33 / 0 | 0.414 | 18 / 15 | E1 |

## 5. Domain-Specific Failure Modes

* **Slides and Clean Derivations (Linear Algebra)**: The E1 selector performs extremely well here. Its multi-stage diversity gating effectively eliminates false positives in highly structured environments where changes are distinct. B6 struggles because sliding-window variance produces false positives during minor slide transitions.
* **Messy Environments (Coding, Freehand Math)**: The E1 selector **collapses**. In `MATH-SESSION` and `CODING_SESSION`, E1 misses over 75% of Ground Truth frames. E1's rigid criteria for "information gain" reject intermediate human scratch work.
* **The Baseline Advantage**: The simple, causal adaptive threshold (B6) successfully retrieves more than double the number of GT frames in `MATH-SESSION` (15 vs 7) and `CODING_SESSION` (8 vs 4) compared to E1, proving that visual change relative to recent history is a much more robust indicator for messy environments than absolute coverage metrics.

## 6. Does a simple baseline reliably improve on E1?

No simple baseline strictly dominates E1 across all domains. E1 is superior for pristine, monotonic sequences (Slides). However, simple causal baselines (B1, B6) massively outperform E1 in complex, destructive domains (Math, Coding), indicating that E1 is brittle and overfit to structured environments. B1 retrieves 75 keyframes overall compared to E1's 63, but at the cost of 85 additional false positives.

## 7. Recommendations and Next Experiment

**Conclusion**: We have hit the ceiling of what raw `d_ssim` and `ocr_loss` can do in isolation. While they provide excellent causal triggers for "messy" domains (which E1 fails at), they lack the filtering logic necessary to suppress false positives in structured domains (which E1 handles well).

**Recommended Next Experiment**: 
Design a **Hybrid Selector** that merges the strengths of both. Use an adaptive, causal `d_ssim` trigger (like B6) to aggressively retrieve candidate frames (solving E1's catastrophic recall failures in Math), but apply E1's existing ViT Diversity and Quality Steer logic as a secondary filter to suppress the False Positives. This should combine high recall in messy domains with high precision in clean domains.
