# Phase 1 & 2 Audit Report: Level 2 Root-Cause Analysis (`E0 L2` Baseline)

**Reference Model & Universe:** `E0 L2` (`RandomForestClassifier(n_estimators=300, class_weight="balanced")`, 47 features, 7-fold `StratifiedGroupKFold`, nested 3-fold `GroupKFold` `F2` threshold tuning).  
**Exact Verified Counts (`N = 4,512` L1 candidates across 21 sessions):**  
- **`TP = 961`** | **`FP = 1,652`** (`567` propagated to L3 FPs = `34.3%`; `1,085` filtered by L3) | **`FN = 145`** (`26` lost GT L3 finals; `119` intermediate states) | **`TN = 1,754`**  
- **Overall L2 Metrics:** `Precision = 0.3678`, `Recall = 0.8689`, `Specificity = 0.5150`, `F1 = 0.5168`, `F2 = 0.6828`.

---

## 1. Domain & Session Error Breakdown

Sources: [`l2_domain_error_analysis.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/l2_root_cause/l2_domain_error_analysis.csv), [`l2_session_error_analysis.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/l2_root_cause/l2_session_error_analysis.csv)

| Domain | L1 | GT L2 | Pred L2 | TP | FP | FN | TN | Prec | Rec | Spec | F2 | Lost L3 Finals | FP → L3 FP | Top FP Push Feature |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Coding** | 1,774 | 554 | 1,462 | 513 | **949** (`57.4%`) | 41 | 271 | 0.3509 | 0.9260 | **0.2221** | 0.6974 | **14** | **465 (`49.0%`)** | `next_d_ssim (+0.0120)` |
| **Math** | 2,222 | 340 | 782 | 241 | **541** (`32.7%`) | **99** | 1,341 | 0.3082 | 0.7088 | 0.7125 | 0.5626 | **12** | 75 (`13.9%`) | `dwell_ratio (+0.0146)` |
| **Slides** | 516 | 212 | 369 | 207 | **162** (`9.8%`) | 5 | 142 | 0.5610 | 0.9764 | 0.4671 | 0.8505 | **0** | 27 (`16.7%`) | `next_edge_change (+0.0174)` |

* **Top FP-producing sessions:** `CPP_constructors_destructors` (**282 FPs**, `165` propagated to L3 FP, Spec `0.1376`), `Python-basic` (**210 FPs**, `57` → L3 FP), `CPP-class_objects_brocode` (**119 FPs**, `70` → L3 FP, **`7` lost L3 finals**), `math-instantenous_rate_of_change` (`116` FPs), `simultenious-equation` (`116` FPs), `math - fator of polynomials` (`104` FPs), `js-basic` (`100` FPs, `60` → L3 FP), `C-basic` (`96` FPs, `41` → L3 FP).
* **Lost GT L3 finals (`26` total):** `CPP-class_objects_brocode` (`7`), `Java-basic-lesson` (`4`), `linear_algebra_session` (`4`), `Math-cylinder_tank` (`3`), `C-basic` (`2`), `math-derivation-using-limit` (`2`), `math_-_basic_of_fraction` (`2`), `js-basic` (`1`), `math - fator of polynomials` (`1`). **Zero lost finals in Slides.**

---

## 2. Feature Comparison & Native RF Tree-Path Drivers

Sources: [`l2_feature_comparison.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/l2_root_cause/l2_feature_comparison.csv), [`l2_feature_effect_sizes.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/l2_root_cause/l2_feature_effect_sizes.csv), [`l2_probability_analysis.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/l2_root_cause/l2_probability_analysis.csv)

* **Why `FP` passes `th_l2` instead of being rejected like `TN` (`FP_vs_TN`):**
  - `log_next_dt` (`d = +0.9246`, `within_session_d = +0.6834`, `MW AUC = 0.7201`)
  - `next_edge_change` (`d = +0.7102`, `fp_contrib_mean = +0.00315` vs `tn = -0.01512`)
  - `next_d_ssim` (`d = +0.6869`, `fp_contrib_mean = +0.00329` vs `tn = -0.02709`)
  - `trailing_5_mean_d_ssim` (`d = +0.6435`), `mean_conf` (`d = +0.6190`), `num_boxes` (`d = +0.5981`).
* **What separates `FP` from `TP` (`FP_vs_TP`):**
  - `log_next_dt` (`d = -0.6643`, `within_session_d = -0.4528`, `overlap = 0.7333`)
  - `next_dt_sec` (`d = -0.4759`), `next_d_layout_iou` (`d = -0.4401`), `next_d_ssim` (`d = -0.4017`), `next_d_ocr_jaccard` (`d = -0.3867`), `min_conf` (`d = -0.3388`).
  - **What separates E2E-fatal L2 FPs (`FP_Propagated_to_L3_vs_TP`):** `num_boxes` (`d = +0.8091`), `unique_tokens` (`d = +0.6317`), `log_next_dt` (`d = -0.5946`), `bbox_height_median` (`d = -0.4821`), `prev_edge_change` (`d = +0.4370`) — i.e., **dense IDE frames with small code fonts, shorter dwell, and recent edge changes**.
* **Threshold & Margin Crowding (`l2_probability_analysis.csv`):**
  - Root tree bias `≈ 0.500` (`class_weight="balanced"`), while inner-CV `F2` tuning sets `th_l2 ∈ [0.225, 0.300]` (mean `0.2748`).
  - Raising `th_l2` blindly by `+0.05` cuts `324` FPs (`1652 → 1328`) **but loses `+14` more GT L3 finals (`26 → 40`)**, proving threshold shifting alone cannot solve L2 precision without sacrificing L3 recall.

---

## 3. Dominant L2 Failure Mechanisms (All 1,652 FPs & 145 FNs)

Source: [`l2_fp_root_causes.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/l2_root_cause/l2_fp_root_causes.csv), [`l2_frame_review.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/l2_root_cause/l2_frame_review.csv), [`l2_fn_frame_review.csv`](file:///z:/reboot%20thesis/candidate%20frame%20selction%20lab/experiments/l2_root_cause/l2_fn_frame_review.csv)

| L2 FP Root-Cause Category | Count | % of 1,652 | Prop → L3 FP | Prop Rate | Slides | Math | Coding |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Redundant / Near-Duplicate of GT State** | **586** | **35.47%** | 141 | 24.1% | 54 (`33.3%`) | **242 (`44.7%`)** | 290 (`30.6%`) |
| **Incomplete Typing / Unsettled Code Edit** | **442** | **26.76%** | **192** | 43.4% | 0 | 0 | **442 (`46.6%`)** |
| **Non-Educational B-Roll / Transition Wipe** | **220** | **13.32%** | **163** | **74.1%** | 14 (`8.6%`) | 51 (`9.4%`) | 155 (`16.3%`) |
| **Incomplete Math Writing / Mid-Derivation** | **162** | **9.81%** | 21 | 13.0% | 0 | **162 (`29.9%`)** | 0 |
| **Scrolling / Viewport Movement** | **101** | **6.11%** | 38 | 37.6% | 25 (`15.4%`) | 29 (`5.4%`) | 47 (`5.0%`) |
| **Slide Animation / Incremental Reveal** | **63** | **3.81%** | 5 | 7.9% | **63 (`38.9%`)** | 0 | 0 |
| **Static Interface / Paused Non-State** | **47** | **2.85%** | 4 | 8.5% | 3 (`1.9%`) | 43 (`8.0%`) | 1 (`0.1%`) |
| **Uncertain / Mixed** | **23** | **1.39%** | 3 | 13.0% | 3 (`1.9%`) | 7 (`1.3%`) | 13 (`1.4%`) |
| **Cursor / Minor UI / Static-Chrome Activity** | **8** | **0.48%** | 0 | 0.0% | 0 | 7 (`1.3%`) | 1 (`0.1%`) |

### Visual Contact Sheet & FN Findings
* **Coding (`contact_sheet_l2_coding_fp_tp_fn_tn.png`):**
  - `js-basic frame_0302.jpg` (`t=302s`, `p=0.737`, `PROP->L3_FP`): Incomplete `else { console.log(...)` edit before `temperature = 75` in `frame_0305.jpg`.
  - `js-basic frame_0003.jpg` (`t=2s`, `p=0.800`, `PROP->L3_FP`): Non-educational `JS` logo intro card.
  - `CPP-class_objects_brocode frame_0440.jpg` (`t=440s`, `p=0.647`, `PROP->L3_FP`): Settled twin of `frame_0439.jpg` (`1s` apart).
* **Math (`contact_sheet_l2_math_fp_tp_fn_tn.png`):**
  - `linear_algebra_session frame_0270.jpg` (`t=270s`, `p=0.813`) & `frame_0483.jpg` (`t=483s`, `p=0.697`): Settled twins `1s` after `frame_0269.jpg` / `frame_0482.jpg` right before slide change (`PROP->L3_FP`).
  - `Math-cylinder_tank frame_0290.jpg` (`t=290s`, `p=0.683`, `PROP->L3_FP`): Mid-erasure/end transition right before end-card.
* **Slides (`contact_sheet_l2_slides_fp_tp_fn_tn.png`):**
  - `research_definition frame_0106.jpg` (`t=106s`, `p=0.887`, `PROP->L3_FP`): Mid-animation car/text fade-in.
  - `research_methodology frame_0298.jpg` (`t=298s`, `p=0.783`, `PROP->L3_FP`): Exact settled twin of `frame_0297.jpg` (`1s` apart).
* **Why `145` L2 FNs (and `22 / 26` Lost GT L3 Finals) Are Missed:**
  - **`136 / 145` (`93.8%`)** of all L2 FNs and **`22 / 26` (`84.6%`)** of lost GT L3 finals have **`next_dt_sec <= 1.5s`** (e.g., `js-basic frame_0292.jpg`, `math - fator of polynomials frame_0640.jpg`, `linear_algebra_session frame_0171.jpg`), because `log_next_dt` (`-0.0426`), `next_dt_sec` (`-0.0451`), and `dwell_ratio` (`-0.0396`) heavily penalize any state followed within 1s by another L1 frame!

---

## 4. Annotation-Policy Ambiguity (Reported Separately)
* **Settled Twins (`possible_annotation_ambiguity = 1`):** `15` strict settled twins (`dt <= 3s`, `ssim_320 >= 0.96`, `next_dt >= 2s`, `pers2 >= 0.85`; `10` Math, `5` Coding) plus dozens of `1s`-apart twins (`frame_0269/0270`, `frame_0482/0483`, `frame_0297/0298`, `frame_0439/0440`) were labelled `GT_L2=1` on one frame and `GT_L2=0` on the visually identical neighbor.
* **Intro / Outro B-Roll Inconsistency:** In Coding (`python_oop frame_0578.jpg` "SMASH that LIKE button", `js-basic frame_0069.jpg` "Who codes in web browser?"), human annotators labelled some B-roll/title cards `GT_L2=1` (making them `TP`s!), while labelling similar B-roll cards `GT_L2=0` elsewhere (`js-basic frame_0003.jpg`).

