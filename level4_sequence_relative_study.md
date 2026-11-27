# Level 4 — Experiment 2: Sequence-Relative Relevance and Scalar Feature Ablation Study

## 1. Audit of Previous Experiments and Discovery of Provenance Shortcuts

### A. Integrity Verification
* **Cross-Validation Integrity**: Verified. All seven sessions participate in Leave-One-Session-Out Cross-Validation (LOSO-CV). All predictions used for evaluation are strictly out-of-fold.
* **Leakage Verification**: Feature scaling (`StandardScaler`) is fitted strictly on the 6 training sessions per fold. No GT labels or test-session statistics are used at inference time.
* **Separation of Universes**: Setting A (Full Level 2, 1,264 frames) and Setting B ($C_3$ candidates, 529 frames) are evaluated independently.
* **Equal Budget Constraint**: All selection methods are benchmarked at an exact matched global budget of **$K = 254$ frames** (79.91% reduction vs Level 2).

### B. Critical Methodological Finding: The `is_e1` Shortcut
In the previous experiment, Scalar-only Logistic Regression reported **ROC-AUC = 0.7221**.
* **Audit Revelation**: The 14 scalar features included `is_e1` (whether the frame was selected by E1) and `is_b6` (whether the frame triggered B6).
* `is_e1` is **not a raw sensory feature**; it is the decision flag of the Level 2.2 E1 submodular optimizer (which ran greedy token coverage and spatial grid coverage).
* When `is_e1` is omitted, cross-validation **ROC-AUC drops from 0.7221 down to 0.6524** ($\Delta = -0.0697$).
* The classifier was largely learning to copy E1's heuristic choices. When restricted to raw sensory measurements, scalar feature discrimination is modest.

---

## 2. Scalar Feature Ablation

All evaluations use 7-fold LOSO-CV with balanced Logistic Regression across the full Level 2 universe (1,264 frames, 126 GT).

### A. Individual Feature Discrimination

| Feature Name | Feature Family | LOSO ROC-AUC | LOSO PR-AUC | TP@254 | F1@254 |
|---|---|:---:|:---:|:---:|:---:|
| **`d_ssim`** | Visual Change | **0.6988** | **0.2180** | **58** | **0.3053** |
| **`quality_score`** | Image Quality | 0.6420 | 0.1475 | 31 | 0.1632 |
| **`z_d_ssim`** | Visual Change | 0.6334 | 0.1971 | 45 | 0.2368 |
| **`is_e1`** | Provenance / Shortcut | 0.6214 | 0.1541 | 66 | 0.3474 |
| **`z_ocr_loss`** | OCR Change | 0.5999 | 0.1357 | 34 | 0.1789 |
| **`spatial_cells_count`** | Spatial / Layout | 0.5992 | 0.1287 | 25 | 0.1316 |
| **`is_b6`** | Provenance / Shortcut | 0.5944 | 0.1289 | 33 | 0.1737 |
| **`token_count`** | OCR / Content | 0.5779 | 0.1166 | 27 | 0.1421 |
| **`unique_token_count`** | OCR / Content | 0.5748 | 0.1150 | 27 | 0.1421 |
| **`ocr_loss`** | OCR Change | 0.5633 | 0.1140 | 31 | 0.1632 |
| **`mean_5_ocr_loss`** | OCR History | 0.5599 | 0.1165 | 26 | 0.1368 |
| **`std_5_d_ssim`** | Visual Volatility | 0.5525 | 0.1097 | 38 | 0.2000 |
| **`std_5_ocr_loss`** | OCR Volatility | 0.4954 | 0.0984 | 20 | 0.1053 |
| **`mean_5_d_ssim`** | Visual History | 0.4096 | 0.0789 | 13 | 0.0684 |

*Key Insight*: Among raw physical features, **only structural visual change ($d_{\text{ssim}}$)** exhibits standalone cross-session generalizability (ROC-AUC = 0.6988). Trailing window averages and raw token counts provide near-random out-of-session discrimination.

### B. Feature Family Ablation

| Feature Family | Features Included | LOSO ROC-AUC | LOSO PR-AUC | TP@254 | F1@254 |
|---|---|:---:|:---:|:---:|:---:|
| **Visual Change Family** | `d_ssim`, `mean_5_d_ssim`, `std_5_d_ssim`, `z_d_ssim` | **0.6836** | **0.2310** | **57** | **0.3000** |
| **Provenance / Baselines** | `is_e1`, `is_b6` | **0.7085** | **0.2051** | **66** | **0.3474** |
| **Physical Scalars (No Provenance)** | All 12 raw physical features | **0.6524** | **0.2049** | **43** | **0.2263** |
| **Image Quality** | `quality_score` | 0.6420 | 0.1475 | 31 | 0.1632 |
| **Spatial / Layout** | `spatial_cells_count` | 0.5992 | 0.1287 | 25 | 0.1316 |
| **OCR / Content Family** | 6 token & OCR loss features | 0.5803 | 0.1173 | 31 | 0.1632 |
| **All 14 Features (Reference)** | All features including provenance | **0.7221** | **0.2444** | **65** | **0.3421** |

---

## 3. Sequence-Relative Feature Engineering

To test whether information deltas relative to sequence context improve generalization, we extracted 12 strictly causal sequence-relative features:

### Feature Definitions

| Feature Name | Type | Mathematical Definition | Educational Intuition |
|---|:---:|---|---|
| `is_group_start` | Causal | $\mathbb{I}(t = 0 \text{ in group } g)$ | Anchor frame indicating a new slide/topic. |
| `delta_tokens_added` | Causal | $\|T_t \setminus T_{t-1}\|$ | New words/symbols added since immediate previous frame. |
| `delta_tokens_removed` | Causal | $\|T_{t-1} \setminus T_t\|$ | Erased words or overwritten code lines. |
| `delta_tokens_net` | Causal | $\|T_t\| - \|T_{t-1}\|$ | Net expansion of visible content. |
| `token_jaccard_dist_prev`| Causal | $1.0 - \frac{\|T_t \cap T_{t-1}\|}{\|T_t \cup T_{t-1}\|}$ | Normalized lexical divergence from previous frame. |
| `spatial_cells_added` | Causal | $\|C_t \setminus C_{t-1}\|$ | Number of newly occupied 16x16 grid cells. |
| `spatial_iou_dist_prev` | Causal | $1.0 - \frac{\|C_t \cap C_{t-1}\|}{\|C_t \cup C_{t-1}\|}$ | Layout shift distance from previous frame. |
| `vit_dist_prev` | Causal | $1.0 - \max(0, \cos(v_t, v_{t-1}))$ | Visual representation shift from previous frame. |
| `time_diff_prev` | Causal | $t_{\text{sec}} - t_{t-1,\text{sec}}$ | Elapsed duration between candidate frames. |
| `cum_group_tokens_added` | Causal | $\|T_t \setminus \bigcup_{\tau < t} T_\tau\|$ | Incremental lexical novelty relative to entire group history. |
| `cum_group_cells_added` | Causal | $\|C_t \setminus \bigcup_{\tau < t} C_\tau\|$ | Incremental spatial novelty relative to entire group history. |
| `cum_group_novelty_ratio`| Causal | $\frac{\|T_t \setminus \bigcup_{\tau < t} T_\tau\|}{\max(1, \|T_t\|)}$ | Proportion of frame content never seen earlier in this topic. |
| `non_causal_ratio_to_max`| **Non-Causal** | $\frac{\|T_t\|}{\max_{f \in g} \|T_f\|}$ | Token density relative to group maximum (requires future). |

*Boundary Handling*: At group start ($t=0$), previous sets are initialized to $\emptyset$, distances default to $1.0$, and duration defaults to $0.0$.

---

## 4. Comparison of Three Feature Representations

Evaluated using balanced Logistic Regression under 7-fold LOSO-CV on the Full Level 2 Universe:

* **Rep A (Physical Scalars)**: 12 causal physical features (no provenance).
* **Rep A+ (Scalars + Provenance)**: 14 features (including `is_e1`, `is_b6`).
* **Rep B (Sequence-Relative Only)**: 12 causal sequence-relative features.
* **Rep C (Combined Causal)**: 24 features (Rep A + Rep B).
* **Rep D (Combined + Non-Causal)**: 25 features (Rep C + group-max token ratio).

### A. Discrimination Performance (Out-of-Fold Metrics)

| Representation | Feature Count | Causality | LOSO ROC-AUC | LOSO PR-AUC |
|---|:---:|:---:|:---:|:---:|
| **Rep A+ (Scalars + Provenance Shortcut)** | 14 | Causal + Pipeline | **0.7221** | **0.2444** |
| **Rep D (Combined + Non-Causal Lookahead)**| 25 | Non-Causal | **0.6532** | 0.1781 |
| **Rep A (Physical Scalars Only)** | 12 | Strictly Causal | **0.6524** | **0.2049** |
| **Rep C (Combined Causal: Rep A + B)** | 24 | Strictly Causal | 0.6188 | 0.1607 |
| **Rep B (Sequence-Relative Only)** | 12 | Strictly Causal | **0.5774** | **0.1238** |

*Core Finding*: Sequence-relative features alone (**Rep B**) have very poor cross-session discrimination (**ROC-AUC = 0.5774, PR-AUC = 0.1238**). Adding them to physical scalars (**Rep C**) *degraded* ROC-AUC from 0.6524 to 0.6188.

### B. Per-Session ROC-AUC Across Representations

| Representation | `slides_AA` | `linear_algebra` | `coding_test` | `CODING_SESSION` | `MATH-SESSION` | `math_test` | `matrix-sesson` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Rep A (Physical Scalars)** | 0.7953 | 0.6526 | 0.8688 | 0.6329 | 0.6370 | 0.7493 | 0.7568 |
| **Rep A+ (With Provenance)** | **0.9354** | 0.6772 | 0.8750 | 0.5992 | 0.6878 | 0.7493 | 0.7027 |
| **Rep B (Sequence-Relative)** | 0.5728 | 0.6737 | 0.6500 | **0.4823** | **0.4861** | 0.6213 | 0.6919 |
| **Rep C (Combined Causal)** | 0.7574 | 0.6632 | 0.8187 | 0.5569 | 0.6131 | 0.7867 | 0.6757 |

*Failure in Unstructured Domains*: In `CODING_SESSION` and `MATH-SESSION`, Rep B achieved **AUC < 0.50** (worse than random guessing). Frame-to-frame token additions peak *during* active typing and hand motion, whereas human keyframes are post-edit settling states where token addition has ceased.

---

## 5. Actual Keyframe Selection at Matched Budget ($K = 254$ Frames)

Classifier discrimination alone does not equal keyframe selection. Here we evaluate:
1. **Top-K Ranking**: Selecting top 254 frames globally by predicted class probability $P(\text{GT} \mid x)$.
2. **MMR with Classifier Relevance**: Using out-of-fold $P(\text{GT} \mid x)$ as relevance $R(f)$ inside MMR ($\lambda=0.6$, ViT Cosine Similarity).
3. **Existing Baselines**: E1 Production Baseline and MMR Baseline.

### Selection Results at Budget $K = 254$ (Total GT = 126)

| Setting | Selection Protocol & Method | TP | FP | FN | Precision | Recall | Micro-F1 |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Setting B ($C_3$ Universe)** | **MMR Baseline (ViT Cosine, $\lambda=0.6$)** | **78** | **176** | **48** | **0.3071** | **0.6190** | **0.4105** |
| Setting B ($C_3$ Universe) | MMR with Classifier Rel (Rep A+ Provenance) | 66 | 188 | 60 | 0.2598 | 0.5238 | 0.3474 |
| Setting B ($C_3$ Universe) | Top-254 Ranking (Rep A+ Provenance) | 65 | 189 | 61 | 0.2559 | 0.5159 | 0.3421 |
| Setting B ($C_3$ Universe) | MMR with Classifier Rel (Rep A Physical) | 56 | 198 | 70 | 0.2205 | 0.4444 | 0.2947 |
| Setting B ($C_3$ Universe) | MMR with Classifier Rel (Rep C Combined) | 55 | 199 | 71 | 0.2165 | 0.4365 | 0.2895 |
| Setting B ($C_3$ Universe) | Top-254 Ranking (Rep C Combined Causal) | 48 | 206 | 78 | 0.1890 | 0.3810 | 0.2526 |
| Setting B ($C_3$ Universe) | Top-254 Ranking (Rep A Physical Scalars) | 47 | 207 | 79 | 0.1850 | 0.3730 | 0.2474 |
| Setting B ($C_3$ Universe) | MMR with Classifier Rel (Rep B Relative) | 46 | 208 | 80 | 0.1811 | 0.3651 | 0.2421 |
| Setting B ($C_3$ Universe) | Top-254 Ranking (Rep B Sequence-Relative) | 44 | 210 | 82 | 0.1732 | 0.3492 | 0.2316 |
| **Setting A (Full L2)** | **E1 Baseline (Production Selector)** | **66** | **188** | **60** | **0.2598** | **0.5238** | **0.3474** |
| Setting A (Full L2) | MMR with Classifier Rel (Rep A+ Provenance) | 67 | 187 | 59 | 0.2638 | 0.5317 | 0.3526 |
| Setting A (Full L2) | Top-254 Ranking (Rep A+ Provenance) | 65 | 189 | 61 | 0.2559 | 0.5159 | 0.3421 |
| Setting A (Full L2) | MMR with Classifier Rel (Rep A Physical) | 45 | 209 | 81 | 0.1772 | 0.3571 | 0.2368 |
| Setting A (Full L2) | Top-254 Ranking (Rep A Physical Scalars) | 43 | 211 | 83 | 0.1693 | 0.3413 | 0.2263 |
| Setting A (Full L2) | MMR with Classifier Rel (Rep C Combined) | 39 | 215 | 87 | 0.1535 | 0.3095 | 0.2053 |
| Setting A (Full L2) | Top-254 Ranking (Rep C Combined Causal) | 37 | 217 | 89 | 0.1457 | 0.2937 | 0.1947 |
| Setting A (Full L2) | Top-254 Ranking (Rep B Sequence-Relative) | 32 | 222 | 94 | 0.1260 | 0.2540 | 0.1684 |

*Crucial Outcome*: **Learned relevance degrades MMR performance.** Using classifier probabilities inside MMR dropped retained GT from **78 down to 55** and reduced F1 from **0.4105 down to 0.2895**.

---

## 6. Per-Session Deep Dive at Budget $K = 254$

Format: `Selected / TP | F1 Score`.

| Session Name | Total GT | MMR Baseline | E1 Baseline | Ranking (Rep A Physical) | Ranking (Rep B Relative) | MMR + Rel (Rep C Combined) |
|---|:---:|---|---|---|---|---|
| **`slides_AA`** | 33 | **42 / 33 \| .880** | 59 / 33 \| .717 | 16 / 5 \| .204 | 46 / 4 \| .101 | 50 / 11 \| .265 |
| **`linear_algebra`** | 19 | **14 / 14 \| .848** | 14 / 13 \| .788 | 8 / 7 \| .519 | 15 / 10 \| .588 | 7 / 6 \| .462 |
| **`coding_test`** | 4 | **8 / 4 \| .667** | 5 / 0 \| .000 | 3 / 1 \| .286 | 4 / 1 \| .250 | 4 / 1 \| .250 |
| **`CODING_SESSION`** | 25 | **105 / 10 \| .154** | 80 / 4 \| .076 | 153 / 17 \| .191 | 164 / 13 \| .138 | 124 / 8 \| .107 |
| **`MATH-SESSION`** | 35 | **57 / 11 \| .239** | 65 / 11 \| .220 | 70 / 11 \| .210 | **12 / 0 \| .000** | 55 / 7 \| .156 |
| **`math_test`** | 5 | **18 / 4 \| .348** | 9 / 2 \| .286 | 3 / 2 \| .500 | 3 / 1 \| .250 | 5 / 3 \| .600 |
| **`matrix-sesson`** | 5 | **10 / 2 \| .267** | 22 / 3 \| .222 | 1 / 0 \| .000 | 10 / 3 \| .400 | 9 / 3 \| .429 |

*Catastrophic Failure in Math*: Rep B (Sequence-Relative) scored **0 / 35 TP in `MATH-SESSION`** because handwritten math does not produce clean dictionary token deltas; the classifier predicted zero probability for all blackboard frames.

---

## 7. Final Decision & Empirical Answers

### 1. Are scalar features useful because of generalizable signals or shortcuts?
* **They were driven by shortcuts.** The previously reported 0.7221 ROC-AUC was powered by `is_e1` (E1's output decision). True physical scalar features alone achieve only **ROC-AUC = 0.6524** and F1 = 0.2263 at budget 254.
* **The sole generalizable physical signal is visual change ($d_{\text{ssim}}$)** (ROC-AUC = 0.6988).

### 2. Do sequence-relative features improve cross-session generalization?
* **No. They degrade generalization.** Causal sequence-relative features alone achieved **ROC-AUC = 0.5774** and collapsed completely on chalkboards (0% recall on `MATH-SESSION`).
* Frame deltas peak during active transitions, whereas keyframes are completed settling states. Static linear models confuse edit activity with keyframe importance.

### 3. Does learned relevance improve MMR over the existing baseline?
* **No. It significantly harms MMR.**
* Existing heuristic relevance ($0.5 \text{tokens} + 0.3 \text{quality} + 0.2 d_{\text{ssim}}$): **TP = 78, F1 = 0.4105**.
* MMR with classifier probability relevance: **TP = 55, F1 = 0.2895** (-29.5% relative F1 drop).
* Supervised probabilities miscalibrate across sessions, destroying MMR's intra-group ranking.

### 4. Does the evidence support another supervised experiment or stopping this direction?
* **Stop frame-level supervised classification entirely.**
* Two consecutive rigorous studies (Frozen ViT and Sequence-Relative Scalars) confirm that point-wise supervised classification is the wrong formulation for educational keyframes. Keyframes are relative sequential milestones, not visual object categories.
* **Recommendation**: Retain the unsupervised sequence optimization paradigm (**MMR / Submodular Set Cover**) and focus all future effort on refining content-distance metrics (MMR-Diff) and solving the upstream Level 3 candidate recall ceiling.
