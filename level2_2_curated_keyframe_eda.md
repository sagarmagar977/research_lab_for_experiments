# Level 2.2 — Exploratory Analysis of Human-Curated Keyframes

## 1. Dataset and Annotation Audit
We extracted annotations from `l2_2_ground_truth.csv` and cross-referenced them against the `features_cache.json` and `grouping_runs.json` (Approach A2) to map each frame to its corresponding L2.1 group. 

**Audit Summary:**
| Session | Groups | GT Frames | Non-GT Frames | Total Frames |
|---------|--------|-----------|---------------|--------------|
| `CODING_SESSION` | 11 | 25 | 309 | 334 |
| `coding_test_frames_l1_curated` | 1 | 4 | 40 | 44 |
| `linear_algebra_session` | 5 | 19 | 15 | 34 |
| `MATH-SESSION` | 8 | 35 | 470 | 505 |
| `math_test_frames` | 2 | 5 | 75 | 80 |
| `matrix-sesson` | 2 | 5 | 37 | 42 |
| `slides_AA` | 33 | 33 | 192 | 225 |
| **Total** | **62** | **126** | **1138** | **1264** |

All GT annotations were mapped successfully. The dataset covers a broad variety of domains including coding, math problem solving, and slide presentations. 

## 2. GT-Only Exploratory Findings
An independent analysis of the 126 Ground Truth (GT) keyframes reveals the following properties:

* **Token Density (`num_tokens`)**: Highly variable (Mean: 38.4, Std: 26.6, Range: 1 to 108). GT frames are not universally dense; some represent intermediate sparse states.
* **OCR Confidence (`mean_conf`)**: Generally high (Mean: 0.887, Median: 0.937), indicating humans strongly prefer readable and clear frames.
* **Spatial Occupancy**: GT frames occupy on average ~15.2% of the total screen space.
* **Position in Group (`is_last_in_group`)**: Only **42.1%** of GT frames are the chronologically final frame of their respective L2.1 group. This confirms that relying strictly on the "last" frame fails for the majority of keyframes.

## 3. Matched GT-versus-non-GT Comparisons
We compared the feature distributions of the 126 GT frames against the 1138 non-GT candidates:

| Feature | GT Mean ± Std | Non-GT Mean ± Std | Effect |
|---------|---------------|-------------------|--------|
| `rel_tokens` | **0.752** ± 0.260 | **0.521** ± 0.255 | GT frames hold significantly more group-relative information. |
| `rel_occupancy` | **0.746** ± 0.258 | **0.530** ± 0.238 | GT frames consume more of the maximum spatial bounding box area of the group. |
| `mean_conf` | **0.887** ± 0.101 | **0.846** ± 0.148 | GT frames are more legible/less blurry. |
| `d_ssim` | **0.052** ± 0.079 | **0.020** ± 0.036 | GT frames undergo **2.6x more** structural change from their immediate predecessor. |
| `ocr_loss` | **0.234** ± 0.267 | **0.184** ± 0.242 | GT frames exhibit *higher* text loss (due to scratch erasures). |
| `is_last_in_group` | **0.421** ± 0.496 | **0.008** ± 0.089 | Highly predictive, but insufficient on its own (misses 58% of GT frames). |

## 4. Temporal and Group-Level Case Studies
* **The "Destructive" Culmination**: In Math sessions, `ocr_loss` spikes right before a GT frame is selected. The instructor erases large factor trees (high density) to write a simple boxed answer (low density). The GT frame thus has high `ocr_loss`, low `rel_tokens`, but is the critical final state.
* **The "Monotonic" Culmination**: In Coding and Slide sessions, content continually grows. The GT frames here are characterized by `rel_tokens ≈ 1.0` and `rel_occupancy ≈ 1.0`. 
* **The "Intermediate" State**: Frames that represent intermediate working steps are often selected based on a sudden structural shift (`d_ssim` spike) where a large chunk of information has finished settling before the next chunk begins.

## 5. Per-Session Findings and Counterexamples
* **Finding**: `rel_tokens` (group-relative density) works perfectly for Slides and Coding but struggles in Math.
* **Counterexample (Math)**: The frame with `rel_tokens = 1.0` in a Math session is often the frame immediately preceding an erasure, which is messy, unreadable, and deliberately discarded by the human curator.
* **Finding**: `is_last_in_group` is predictive for basic Slides but fails for complex derivations.
* **Counterexample (All domains)**: 57.9% of GT frames are *not* the last frame, meaning intermediate state tracking is mandatory. 

## 6. Ranked Candidate Feature Families
Based on empirical EDA, we propose the following families for future engineering:

1. **Group-Relative Spatial Occupancy (`rel_occupancy`)**
   * *Observation*: Performs similarly to `rel_tokens` but is more robust to OCR failures on math symbols.
   * *Definition*: `Sum(Box_Area) / Max_Sum(Box_Area_in_Group)`
2. **Text Readability / OCR Confidence (`mean_conf`)**
   * *Observation*: Humans actively avoid blurry/occluded text states.
   * *Definition*: Mean confidence of detected OCR regions.
3. **Transient Structural Jumps (`d_ssim_spike`)**
   * *Observation*: GT frames repeatedly follow a large structural shift.
   * *Definition*: Derivative or Z-score of `d_ssim` across a local temporal window.
4. **End-of-Activity Anchors**
   * *Observation*: Being the last frame is a strong, though incomplete, indicator.
   * *Definition*: Temporal proximity to the group boundary (`is_last_in_group`).

## 7. Unresolved Questions and Recommended Next Experiments
* **Unresolved Question**: How can we automatically differentiate a "pedagogical erasure" (making room for an answer, meaning we should save the pre-erasure state) from a "mistake erasure" (where the pre-erasure state is useless)?
* **Recommended Next Experiment**: Investigate local temporal derivatives (e.g., Z-scores of `ocr_loss` and `d_ssim` within a 5-frame sliding window) to detect "settling points" without requiring future knowledge of the entire group.

*(Plots and descriptive data distributions have been updated and saved to `scratch/research_output/`)*
