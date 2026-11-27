# Level 2.2 — Validate EDA Findings Across All Curated Sessions

## 1. Verified Dataset Manifest and Discrepancies

We audited the dataset mapping across the seven provided sessions.

* **Verified Counts**: 126 GT frames, 1138 Non-GT frames across 62 groups.
* **Overlaps / Duplicates**: A nave cross-session intersection flagged significant overlaps (e.g., `MATH-SESSION` sharing 19 frame IDs with `CODING_SESSION`). Upon inspection, this is a **filename collision artifact** (e.g., both sessions contain a `frame_0180.jpg`), not actual duplicated video content. 
* **Conclusion on Integrity**: The sessions represent independent data and domain types. We can proceed with the analysis.

## 2. Per-Session Feature Performance

We evaluated candidate features using ROC-AUC (where 0.5 is random, 1.0 is perfect positive discrimination, and < 0.5 indicates negative discrimination).

| Feature | Coding (n=334) | Math (n=505) | L. Algebra (n=34) | Matrix (n=42) | Slides (n=225) | Math Test (n=80) | Coding Test (n=44) |
|---------|----------------|--------------|-------------------|---------------|----------------|------------------|--------------------|
| `rel_tokens` | 0.622 (+) | 0.605 (+) | 0.509 (+) | 0.581 (+) | **1.000** (+) | 0.617 (+) | **0.788** (+) |
| `rel_occupancy` | 0.643 (+) | 0.587 (+) | 0.502 (+) | 0.570 (+) | **1.000** (+) | 0.645 (+) | **0.806** (+) |
| `d_ssim` | 0.685 (+) | 0.614 (+) | **0.804** (+) | **0.772** (+) | 0.715 (+) | **0.918** (+) | **0.942** (+) |
| `ocr_loss` | 0.514 (-) | 0.524 (+) | **0.815** (+) | 0.518 (+) | 0.619 (+) | 0.681 (+) | 0.692 (+) |
| `mean_conf` | 0.516 (-) | 0.508 (+) | 0.691 (+) | 0.611 (-) | 0.786 (+) | 0.744 (-) | 0.569 (+) |

**Key Findings:**
* `rel_tokens` and `rel_occupancy` perfectly separate GT from non-GT in `slides_AA` (AUC 1.0) but are mediocre in Math (AUC 0.58-0.61).
* `d_ssim` (structural change from previous frame) is the most consistently strong discriminator across *all* domains, especially in destructive environments (Math, Linear Algebra).

## 3. Leakage and Group-Construction Risks (`rel_tokens`, `rel_occupancy`, `is_last_in_group`)

**CRITICAL FINDING: Future Data Leakage**
* The current definition of `rel_tokens` and `rel_occupancy` divides the current frame's value by the **maximum value in the entire L2.1 group**. 
* Because the selector evaluates frames sequentially in real-time, it **cannot know the group maximum** until the group has ended.
* Similarly, `is_last_in_group` cannot be computed without looking ahead to see if the next frame belongs to a new group.
* *Correction*: These features are currently invalid for real-time inference. They must be redefined as a rolling relative max (e.g., maximum seen *so far* in the group), or computed after a delay buffer.

**Distortion by Group Size**: There is a -0.47 correlation between `group_size` and GT `rel_tokens`. In larger groups, the human-selected GT frame is significantly less likely to represent the peak maximum token count (often because larger groups contain intermediate clutter).

## 4. Validation of OCR Confidence (`mean_conf`)

* **Observation**: `mean_conf` has weak and highly variable discrimination (positive in some sessions, negative in others). 
* **Edge Cases**: We identified multiple GT frames in `MATH-SESSION` with very low mean confidence (e.g., `frame_0209.jpg` at 0.51). These frames contain sparse math symbols or hand-drawn graphs that the OCR engine flags as low-confidence but are highly valuable to human learners.
* **Conclusion**: `mean_conf` should **not** be used as a hard threshold, as it will explicitly filter out valid mathematical equations.

## 5. Feature Redundancy and Incremental Value

Pearson correlations among features reveal:
* `rel_occupancy` and `rel_tokens` are highly redundant ($r = 0.92$). We only need one. Given `rel_occupancy`'s slight edge in math/coding tests and robustness to OCR symbol failure, it is preferable.
* `d_ssim` and `ocr_loss` are moderately correlated ($r = 0.40$), but `d_ssim` captures non-text visual changes (e.g., drawing a line) that `ocr_loss` misses.
* `num_tokens` correlates with `mean_conf` ($r = 0.58$), meaning denser frames tend to be cleaner text (likely printed rather than handwritten).

## 6. Ranked Shortlist of Justified Features

1. **`d_ssim` (Transient Structural Jump)**: The most consistent, domain-agnostic discriminator. Does not suffer from future leakage (it compares to the immediate past).
2. **`ocr_loss` (Erasure / Content Removal)**: Crucial for detecting the "destructive culmination" in Math sessions where an answer replaces a large derivation.
3. **Rolling `rel_occupancy` (Monotonic Growth Indicator)**: Highly effective for coding and slides. Must be implemented as *occupancy relative to the max seen so far*, rather than the absolute group max.

## 7. Features to Reject

* **`rel_tokens` (Group Max)**: Rejected due to future data leakage and >90% redundancy with `rel_occupancy`.
* **`is_last_in_group`**: Rejected due to future data leakage and total failure in Math domains (where the last frame is often blank or erasing the board).
* **`mean_conf`**: Rejected as a primary signal because it penalizes valid handwritten math.

## 8. Recommended Next Experiment

**Objective**: Test a "Rolling Settling Point" selector based on `d_ssim` and `ocr_loss`.
**Reasoning**: Since we cannot use future information (`is_last_in_group`, full-group max tokens), we need a causal feature. The data shows GT frames frequently occur right after a large structural shift (`d_ssim` spike) or text erasure (`ocr_loss` spike) has "settled". 
**Next Step**: Calculate the temporal Z-score of `d_ssim` over a 5-frame trailing window. If the current frame has a low `d_ssim` (it is stable) but a recent frame had a massive `d_ssim` (a jump occurred), flag it as a candidate. 
