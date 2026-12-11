# L3 False-Positive Root-Cause Analysis — Configuration C (`C_E0L2_FullCFL3`)

**Reference Configuration:** `E0 L2 + Full Cross-Fitted L3` (`4,512` L1 candidates → `2,613` predicted L2 states → `973` predicted finals; **`TP = 305`**, **`FP = 668`**, **`FN = 89`** [`26` dropped at L2 + `63` rejected at L3], **`TN = 3,450`** [`1,873` filtered at L2 + `1,577` rejected at L3]; `Precision = 0.3135`, `Recall = 0.7741`, `F1 = 0.4462`, `F2 = 0.5983`).

**Exact Reproduction Verified:** [`replay_verification.json`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/replay_verification.json) confirms `TP=305, FP=668, FN=89, TN=3450` and exact per-fold confusion-matrix agreement across all 7 outer folds (`0..6`) of [`abcd_fold_metrics.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/final_validation_abcd/outputs/abcd_fold_metrics.csv). Native exact Random Forest tree-path contributions (`bias + Σ contrib_j == pred_l3_prob`, max error `< 1e-5`) were extracted strictly out-of-fold using each fold's saved `fold_{f_idx}_l3_bundle.joblib`.

---

## Executive Answers

1. **Why are the 668 false positives classified as positive?**
   - **Primary cause (84.9% of all FPs = `567 / 668`):** Upstream E0 L2 passes `1,507` non-state background frames (`gt_l2_state == 0`) into L3, and **L3's `win5s_ink_erased`, `win5s_d_ssim`, `visual_containment_fwd_ink`, and `next_state_grid_*` features fire whenever content changes/scrolls/clears over the next 5s** — pushing `567` L2 background frames (mostly mid-typing, scrolling, near-duplicates, or intro/transition frames) above L3's low `F2`-tuned thresholds (`0.175–0.300`, mean `0.232`).
   - **Secondary cause (15.1% of all FPs = `101 / 668`):** Genuine intermediate states (`gt_l2_state == 1`) that are either near-duplicates of a true final keyframe or intermediate coding/math steps followed by a scroll/clear.
2. **Which features contribute most to these errors?**
   - [`feature_importance_fp_tp.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/feature_importance_fp_tp.csv): **`win5s_ink_erased`** (`+0.02044` mean FP contribution, positive push on **`73.5%`** of all FPs, `gap_fp_minus_tn = +0.0624`, Cohen's `d = +1.617` vs `TN_in_L3`), followed by **`win5s_d_ssim`** (`52.1%` pos push on FPs), **`ink_erased_next_state`** (`48.2%`), **`visual_containment_fwd_ink`** (`62.9%`), **`next_state_grid_p95_mad`** (`53.4%`), and **`next_state_grid_max_mad`** (`57.9%`).
3. **Are the errors primarily feature-related, temporal, domain-specific, annotation-related, or threshold-related?**
   - **Combined upstream + domain-specific + threshold/calibration:**
     - **Domain-concentrated:** **79.5% (`531 / 668`)** of all FPs occur in **Coding** (`87.6%` from `gt_l2_state == 0`), **14.7% (`98`)** in **Math**, and only **5.8% (`39`)** in **Slides**.
     - **Calibration/threshold amplification:** `class_weight="balanced"` sets every RF root bias to **`~0.500`**, while inner-CV `F2` tuning lowers `th_l3` to **`0.175–0.300`**. Consequently, **`203 / 668` (`30.4%`)** of all FPs sit in the narrow **`[0.00, 0.05)`** probability margin just above `th_l3` (vs only `39` TPs in that band).
4. **Which root causes account for the largest share of false positives?**
   - **Transient / Incomplete State (`gt_l2_state == 0`)**: **`301` (`45.06%`)**
   - **Redundant / Near-Duplicate of GT Final or Preserved Later**: **`278` (`41.61%` = `156 + 122`)**
   - **Scrolling / Viewport Shift**: **`41` (`6.14%`)**
   - **Disappearing / Unrecovered Intermediate Step (`gt_l2_state == 1`)**: **`24` (`3.59%`)**
   - **Valid Intermediate State Preserved Later (`gt_l2_state == 1`)**: **`19` (`2.84%`)**
   - **UI / Chrome / Cursor & Other L2 FP**: **`5` (`0.75%`)**
5. **Three highest-priority experiments:** (1) **Scroll-aware & duplicate-suppression features** (`vertical_scroll_shift` + `prev_state_ssim_320` deduplication), (2) **Domain-aware L2/L3 threshold calibration or precision-constrained L2 filtering for Coding**, and (3) **L3 probability calibration (isotonic/Platt) + transition-stealing guard**.

---

## 1. Domain & Session Error Concentration

Sources: [`domain_error_analysis.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/domain_error_analysis.csv), [`session_error_analysis.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/session_error_analysis.csv)

| Domain | L1 | Pred L2 | GT Finals | Pred Finals | TP | FP | FN | Precision | Recall | F2 | FPs from `GT_L2=0` | Top FP Push Feature |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Coding** | 1,774 | 1,462 | 266 | 741 | 210 | **531** (`79.5%`) | 56 | 0.2834 | 0.7895 | 0.5817 | **465 (`87.6%`)** | `win5s_ink_erased (+0.0209)` |
| **Math** | 2,222 | 782 | 70 | 138 | 40 | **98** (`14.7%`) | 30 | 0.2899 | 0.5714 | 0.4785 | **75 (`76.5%`)** | `win5s_ink_erased (+0.0198)` |
| **Slides** | 516 | 369 | 58 | 94 | 55 | **39** (`5.8%`) | 3 | 0.5851 | 0.9483 | 0.8436 | **27 (`69.2%`)** | `win5s_d_ssim (+0.0203)` |

* **Top FP-producing sessions:** Just 2 Coding sessions — `CPP_constructors_destructors` (**174 FPs**, Precision `0.130`, `94.8%` `GT_L2=0`) and `CPP-class_objects_brocode` (**85 FPs**, Precision `0.150`, `82.4%` `GT_L2=0`) — generate **38.8% (`259 / 668`)** of all FPs, followed by `js-basic` (`65`), `Python-basic` (`62`, Precision `0.114`), `C-basic` (`56`), `python_oop` (`54`), and `Java-basic-lesson` (`35`). In Math, `simultenious-equation` (`23`), `math_-_basic_of_fraction` (`18`), `math-instantenous_rate_of_change` (`17`), and `math - fator of polynomials` (`16`) lead.

---

## 2. Feature Comparison (`FP vs TP`, `FP vs TN_in_L3`, `FN_in_L3 vs TP`)

Sources: [`feature_group_comparison.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/feature_group_comparison.csv), [`feature_effect_sizes.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/feature_effect_sizes.csv)

* **What separates `FP` from `TN_in_L3` (`FP_vs_TN_in_L3`):**
  - `win5s_ink_erased`: Cohen's `d = +1.6169` (`within_session_d = +1.3511`, `MW AUC = 0.8568`, `q = 3.1e-156`)
  - `ink_erased_next_state`: `d = +1.4717` (`within_session_d = +1.1404`)
  - `next_state_grid_p95_mad`: `d = +1.2454` | `visual_containment_fwd_ink`: `d = -1.2356` | `win5s_d_ssim`: `d = +1.2047`
* **What separates `FP` from `TP` (`FP_vs_TP`):**
  - `next_state_ocr_loss`: `d = -0.9125` (`within_session_d = -0.7958`, `overlap = 0.6154`) — **TPs lose much more OCR text to the next state than FPs.**
  - `next_state_conf_weighted_ocr_loss`: `d = -0.8638` | `next_state_active_ocr_loss`: `d = -0.8253` | `next_state_ocr_jaccard_dist`: `d = -0.8165` | `next_state_layout_iou_dist`: `d = -0.7644`.
* **Why FPs look like TPs to the model:** `win5s_ink_erased` (`d = -0.4564`, `overlap = 0.7788`), `visual_containment_fwd_ink` (`d = +0.4868`, `overlap = 0.7457`), `next_state_grid_max_mad` (`d = -0.3083`, `overlap = 0.8489`), and `max_prev_state_ssim` (`d = +0.2922`, `overlap = 0.8317`) have **75%–85% distribution overlap** between FP and TP. Meanwhile, `win5s_ink_erased` + `visual_containment_fwd_ink` co-push positively on **`51.5%`** of all FPs!
* **Why `63` `FN_in_L3` frames are missed (`FN_in_L3_vs_TP`):** `ink_erased_next_state` (`d = -1.4316`), `win5s_ink_erased` (`d = -1.3767`), `next_state_conf_weighted_ocr_loss` (`d = -1.3660`), `next_state_ocr_loss` (`d = -1.3584`) are all drastically lower on `FN_in_L3` — because a near-duplicate or transition frame immediately after the true final **steals** the transition signal.

---

## 3. Threshold & Calibration Diagnostics

Source: [`probability_threshold_analysis.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/probability_threshold_analysis.csv)

* **Root bias vs. threshold gap:** Because `class_weight="balanced"` sets `mean_tree_bias ≈ 0.500` while inner-CV `F2` tuning picks `th_l3 ∈ [0.175, 0.300]` (mean `0.232`), **`242` predictions** fall in `margin_[0.00, 0.05)` where **`203` (`83.9%`) are FPs** and only `39` are TPs.
* **Counterfactual threshold shift:** Raising `th_l3` by `+0.05` (`0.232 → 0.282`) cuts FPs by `201` (`668 → 467`), raising Precision `0.3135 → 0.3629` and F1 `0.4462 → 0.4720`, at a recall cost of `0.7741 → 0.6751` (`F2: 0.5983 → 0.5760`).

---

## 4. Visual Inspection & Root-Cause Taxonomy

Sources: [`fp_root_cause_categories.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/fp_root_cause_categories.csv), [`fp_frame_review.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/fp_frame_review.csv), [`fn_frame_review.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/fn_frame_review.csv), and contact sheets under [`visuals/`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/fp_root_cause_c/visuals).

| Root-Cause Category | Total FP | % of 668 | Slides | Math | Coding | Visual Evidence Verified in Contact Sheets |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Transient / Incomplete State (`GT_L2=0`)** | 301 | **45.06%** | 14 (`35.9%`) | 24 (`24.5%`) | 263 (`49.5%`) | `CPP-class_objects_brocode` `frame_0612.jpg` (`t=612s`, mid-typing `car1.bra`); `research_defense_questions` `frame_0498.jpg` (`t=498s`, curtain wipe); `js-basic` `frame_0068.jpg`, `C-basic` `frame_0004.jpg` (intro/meme B-roll). |
| **Redundant / Near-Duplicate of GT Final** | 156 | **23.35%** | 9 (`23.1%`) | 49 (`50.0%`) | 98 (`18.5%`) | `math_-_basic_of_fraction` `frame_0269.jpg` (`t=269s`, `p=0.877`) & `frame_0625.jpg` (`t=625s`, `p=0.853`) right before board clear; `math-derivation-using-limit` `frame_0404.jpg`; `CPP_constructors_destructors` `frame_0439.jpg` (duplicate terminal); `research_methodology` `frame_0298.jpg`. |
| **Redundant / Content Preserved Later** | 122 | **18.26%** | 9 (`23.1%`) | 18 (`18.4%`) | 95 (`17.9%`) | `Math-cylinder_tank` `frame_0188.jpg`; `linear_algebra_session` `frame_0325.jpg`; `Java-basic-lesson` `frame_0583.jpg`. |
| **Scrolling / Viewport Shift** | 41 | **6.14%** | 3 (`7.7%`) | 2 (`2.0%`) | 36 (`6.8%`) | `CPP_constructors_destructors` `frame_0323.jpg` (`t=323s`, `p=0.687`, incomplete `BankAccount(...)` cut off right before IDE scroll in `frame_0325.jpg`). |
| **Disappearing / Unrecovered Interm. Step (`GT_L2=1`)** | 24 | **3.59%** | 3 (`7.7%`) | 5 (`5.1%`) | 16 (`3.0%`) | `js-basic` `frame_0048.jpg` (`t=48s`, browser screen before slide). |
| **Valid Interm. State Preserved Later (`GT_L2=1`)** | 19 | **2.84%** | 1 (`2.6%`) | 0 (`0.0%`) | 18 (`3.4%`) | Intermediate coding states whose content remains visible later. |
| **UI / Chrome / Cursor & Other L2 FP** | 5 | **0.75%** | 0 (`0.0%`) | 0 (`0.0%`) | 5 (`0.9%`) | Small localized UI/cursor shifts. |

**Key Visual Finding (Transition-Stealing Coupling):** In both Math (`frame_0268 → 0269 → black`, `0403 → 0404 → endcard`) and Slides (`research_methodology` `0297 → 0298 → next slide`, `research_defense_questions` `0487 → 0498 [curtain] → 0499`), an upstream L2 duplicate/transition frame immediately after a true final steals the forward-erasure signal — simultaneously creating an **FP** (`frame_0298`, `p=0.530`) and an **FN** (`frame_0297`, `p=0.183`).

---

## 5. Evidence-Based Experimental Proposals (Not Implemented)

### Top-3 Highest-Priority Isolated Experiments

1. **Priority 1 — Upstream Near-Duplicate & Scroll-Aware L3 Filtering (`prev_state_ssim_320`, `vertical_scroll_shift`, & Transition-Stealing Guard):**
   - **Evidence:** `41.6%` (`278/668`) of all FPs are redundant/near-duplicates (`50.0%` of Math FPs) and `6.1%` (`41/668`) are scroll shifts, while `63` FNs lose forward-loss signal to adjacent duplicates.
   - **Expected Benefit:** Directly targets both the `278` redundant FPs and the `63` `FN_in_L3` misses; suppresses `ink_erased_next_state` false alarms during IDE scrolling.
   - **Recall Trade-off:** Low risk if gated by high visual similarity (`prev_state_ssim_320 >= 0.94`) + low `prev_state_active_ocr_loss` rather than hard dropping.
   - **Isolated Ablation:** Add `prev_state_ssim_320`, `vertical_scroll_shift_next_state`, and `max_2step_fwd_ocr_loss` (skipping a near-duplicate `k+1`!) in an isolated `experiments/` script on the identical 7-fold SGKF splits.

2. **Priority 2 — Domain-Aware Coding L2 Settling & Active-Chrome Filtering:**
   - **Evidence:** Coding produces `79.5%` (`531/668`) of all FPs, and `87.6%` (`465/531`) of them are `gt_l2_state == 0` leaked by `E0 L2` (e.g., `CPP_constructors_destructors` `165` L2-FP leaks).
   - **Expected Benefit:** Cutting Coding L2 FP leakage by 30–40% removes ~140–185 downstream L3 FPs without altering L3 recall on true states.
   - **Recall Trade-off:** Must monitor `upstream_final_retention` (`0.9340` baseline) so completed terminal/code frames are not dropped.
   - **Isolated Ablation:** Evaluate Coding-specific `E3` (`active_ocr` + `token_persistence_fwd` + `line_count_delta`) + `E2` inside L2 with a precision-constrained inner-CV objective (`max F2 s.t. Specificity >= 0.35`) in an isolated E2E script.

3. **Priority 3 — L3 Probability Calibration (`CalibratedClassifierCV` Isotonic/Sigmoid) + Margin-Aware Thresholding:**
   - **Evidence:** `class_weight="balanced"` forces `bias ≈ 0.500` while `th_l3 ≈ 0.232`, packing **`203` FPs (`30.4%`)** vs only `39` TPs into `margin_[0.00, 0.05)`.
   - **Expected Benefit:** Calibrated probabilities align `th_l3` with true posterior odds (`F1` / `F2` stability across folds, reducing fold `th_l3` variance `0.175–0.300`).
   - **Recall Trade-off:** Raising effective threshold trades marginal recall (`0.774 → 0.675` at `+0.05` uncalibrated) for `+4.9%` Precision and `+2.6%` F1; calibration should be tested with `F2` vs `F1.5` inner-CV tuning.
   - **Isolated Ablation:** Compare uncalibrated RF vs fold-internal `CalibratedClassifierCV(method="sigmoid"/"isotonic", cv=3)` on identical 7-fold cross-fitted L2 streams.

