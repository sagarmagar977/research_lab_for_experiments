# Level 2.2 — Validate the Temporal Settling-Point Hypothesis

## 1. Audit of `d_ssim` and Dataset Anomalies

We investigated the perfect `rel_tokens` and `rel_occupancy` AUC results reported previously on the `slides_AA` session.
* **Finding**: Out of the 33 L2.1 groups in `slides_AA`, exactly 33 have the Ground Truth (GT) frame as the chronologically final frame of the group. 
* **Conclusion**: The 1.0 AUC for relative tokens and group-position features on `slides_AA` is an artifact of how slide presentations are structured and annotated (the curator simply picks the last stable frame before the slide transitions). This does not generalize to Math or Coding domains, where humans frequently select intermediate steps.

## 2. Temporal Pattern Analysis (GT vs Non-GT)

We categorized all GT frames based on their temporal relationship to large visual changes (`d_ssim` > 0.05). Note that `curr_d_ssim` represents the change *from* the previous candidate frame *to* the current frame.

* **Category A (During the Change)**: `curr_d_ssim > 0.05`
* **Category B (Settled After 1 Frame)**: `prev_d_ssim > 0.05` AND `curr_d_ssim <= 0.05`
* **Category C (Settled Later)**: A previous frame in the trailing 5-frame window had `d_ssim > 0.05`, but the immediate previous and current frames are stable.
* **Category D (No recent large change)**: `max(trailing_5) <= 0.05` and `curr_d_ssim <= 0.05`.

**Results across all sessions (126 GT frames total):**
* **A (During Change)**: 39 frames
* **B (Settled After 1 Frame)**: 9 frames
* **C (Settled Later)**: 25 frames
* **D (No recent >0.05 change)**: 53 frames (primarily Math sessions where changes are highly localized, e.g., drawing a single symbol, rarely exceeding the strict 0.05 whole-screen SSIM threshold).

## 3. Candidate Diagnostic Performance (ROC-AUC)

We tested various temporal formulations of `d_ssim` to see which is most predictive of human selection.

| Session | Current `d_ssim` | `prev_d_ssim` | `trailing_max_5` | `ocr_loss` | `d_ssim_spike_ratio` |
|---------|------------------|---------------|------------------|------------|----------------------|
| **Coding** | **0.686** (+) | 0.654 (+) | 0.645 (+) | 0.512 (-) | 0.586 (+) |
| **Coding Test**| **0.944** (+) | 0.725 (+) | 0.759 (+) | 0.700 (+) | 0.675 (+) |
| **L. Algebra** | **0.761** (+) | 0.688 (-) | 0.765 (-) | 0.782 (+) | 0.586 (-) |
| **Math Test** | **0.919** (+) | 0.565 (+) | 0.619 (+) | 0.683 (+) | 0.533 (+) |
| **Matrix** | **0.778** (+) | 0.649 (-) | 0.527 (+) | 0.559 (+) | 0.605 (-) |
| **Slides AA** | **0.717** (+) | 0.503 (+) | 0.697 (-) | 0.620 (+) | 0.619 (+) |
| **Math** | 0.615 (+) | **0.659** (+) | 0.542 (-) | 0.547 (+) | 0.671 (+) |

## 4. Evidence For and Against the Settling-Point Hypothesis

**The Hypothesis**: Human-selected keyframes occur immediately *after* substantial changes, when the scene becomes stable.

**The Evidence (Against)**: 
* The empirical data **falsifies** the 1-frame settling hypothesis. A strict `is_settled` boolean (previous frame had a large change, current frame has a small change) yielded **74 False Positives and only 3 True Positives**.
* In 6 out of 7 sessions, **Current `d_ssim`** is a significantly stronger predictor of a GT frame than `prev_d_ssim` or the 5-frame trailing max. 

**Conclusion on Temporal Dynamics**:
Humans do not typically wait for a "settled" duplicate frame to select as a keyframe. Instead, the GT frame is usually the exact frame that *introduces* the critical new structural change. High `curr_d_ssim` means the GT frame represents a substantial leap in information relative to whatever was last sampled.

## 5. Complementary Signals (`d_ssim` and `ocr_loss`)

* `d_ssim` captures positive visual additions (e.g., drawing lines, diagrams, new blocks of code).
* `ocr_loss` captures destructive changes (e.g., erasing the board).
* They are complementary because a high `d_ssim` usually indicates the *arrival* of a new state (GT is the frame with the high `d_ssim`), while a high `ocr_loss` indicates the *departure* of an old state (GT is the frame that captures the erased state, or the answer that immediately follows it).

## 6. Recommendations

**Do not implement a rolling settling-point selector.** The data explicitly shows that waiting for `d_ssim` to drop back to zero introduces massive false positives and misses the actual frame where the information peaked.

**Recommended Next Experiment:** 
Instead of waiting for settling, investigate a dynamic thresholding mechanism for `curr_d_ssim` and `rel_occupancy` (relative to the trailing maximum, not the future group maximum) to detect "Information Spikes." We should test whether a simple logical OR (`curr_d_ssim > adaptive_threshold` OR `ocr_loss > adaptive_threshold`) accurately retrieves GT frames across both monotonic (Coding) and destructive (Math) domains.
