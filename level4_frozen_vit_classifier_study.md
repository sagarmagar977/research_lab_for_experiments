# Experiment: Frozen ViT + Supervised Keyframe Classification Study

## 1. Executive Summary & Core Conclusion

* **Core Finding**: Supervised frame-level classification using frozen `ViT-B/16` embeddings (768 dimensions) **fails completely under Leave-One-Session-Out Cross-Validation (LOSO-CV)**.
* **Empirical Performance**:
  - `ViT-only Logistic Regression` achieved out-of-fold **ROC-AUC = 0.4186** (worse than random guessing).
  - Under matched budget $K = 254$ frames, ViT-only captured only **23 / 126 GT keyframes** in the Level 2 universe (**F1 = 0.1211**, Precision = 9.06%) and **34 / 126 GT** in the $C_3$ universe (**F1 = 0.1789**).
  - Production baseline **E1 captured 66 GT keyframes (F1 = 0.3474)**, and **MMR captured 78 GT keyframes (F1 = 0.4105)** at the exact same budget of 254 frames.
* **The Fusion Curse**: Concatenating the 768 ViT dimensions with 14 scalar/OCR features dropped cross-validation ROC-AUC from **0.7221 (Scalar-only) down to 0.5372 (Feature-Fusion)**, degrading F1 from 0.3421 to 0.1368.
* **Why Supervised ViT Fails**: Pretrained ViT embeddings represent *macro visual scene identity* (background room layout, slide template, IDE theme), not *instructional progress*. Under LOSO-CV, models fit domain-specific visual artifacts from the 6 training sessions and fail entirely when evaluated out-of-domain on the 7th session (e.g. models trained on chalkboards predict near-zero keyframe probabilities on white slides).
* **Unsupervised MMR Superiority**: Unsupervised diversity objectives (MMR, Submodular Set Cover) operate on *relative intra-sequence diversity* without fitting a global appearance prior, making them immune to cross-session distribution shift.

---

## 2. Dataset and Label Audit

### A. Universe Verification & Class Imbalance
Across all seven curated sessions, every frame is identified by a session-qualified UID (`session_id/frame_xxxx.jpg`), preventing collisions. Every frame has cached `ViT-B/16` representations (768 dimensions, float32) and Level 2 transition/grouping features.

| Session Name | Level 2 Frames | Pos (GT) | Neg | L2 Imbalance | $C_3$ Candidates | Pos in $C_3$ | Neg in $C_3$ | $C_3$ Imbalance |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`slides_AA`** | 225 | 33 | 192 | 5.8 : 1 | 94 | 33 | 61 | 1.8 : 1 |
| **`linear_algebra_session`** | 34 | 19 | 15 | 0.8 : 1 | 18 | 17 | 1 | 0.1 : 1 |
| **`coding_test_frames_l1_curated`** | 44 | 4 | 40 | 10.0 : 1 | 18 | 4 | 14 | 3.5 : 1 |
| **`CODING_SESSION`** | 334 | 25 | 309 | 12.4 : 1 | 160 | 12 | 148 | 12.3 : 1 |
| **`MATH-SESSION`** | 505 | 35 | 470 | 13.4 : 1 | 184 | 25 | 159 | 6.4 : 1 |
| **`math_test_frames`** | 80 | 5 | 75 | 15.0 : 1 | 28 | 4 | 24 | 6.0 : 1 |
| **`matrix-sesson`** | 42 | 5 | 37 | 7.4 : 1 | 27 | 4 | 23 | 5.8 : 1 |
| **Total Pooled** | **1,264** | **126** | **1,138** | **9.0 : 1** | **529** | **99** | **430** | **4.3 : 1** |

*Ceiling Constraint*: A classifier operating on $C_3$ can select at most **99 / 126 GT keyframes** (78.57% maximum recall). The remaining 27 GT frames were excluded upstream in Level 3.

---

## 3. Evaluated Model Formulations & Preprocessing

All models use **Leave-One-Session-Out Cross-Validation (LOSO-CV)**:
1. Hold out session $s \in \{1..7\}$ for testing.
2. Train model on remaining 6 sessions.
3. Fit `StandardScaler` strictly on the 6 training sessions; transform test session $s$.
4. Compute out-of-fold class posterior $P(\text{GT} \mid x)$.

### Model Architectures Evaluated:
1. **ViT-only Logistic Regression**: L2-regularized logistic regression ($C=1.0$) on 768-dim ViT embeddings with `class_weight='balanced'`.
2. **ViT-only RBF-SVM**: Support Vector Classifier with Radial Basis Function kernel ($C=1.0$), `class_weight='balanced'`, Platt probability scaling.
3. **Scalar-only Logistic Regression (Ablation)**: Logistic regression on 14 causal scalar features (`token_count`, `unique_token_count`, `spatial_cells_count`, `quality_score`, $d_{\text{ssim}}$, $\text{ocr\_loss}$, trailing 5-frame means/stds, z-scores, $E1/B6$ flags).
4. **Feature-Fusion Logistic Regression**: 768-dim ViT concatenated with 14 scalar features (782 dimensions).
5. **Feature-Fusion RBF-SVM**: 782-dim concatenated representation with RBF kernel.

---

## 4. Cross-Validation Results

### A. Discrimination Ability (Out-of-Fold ROC-AUC)

| Model Representation | Feature Dimensions | LOSO-CV ROC-AUC | Outcome vs Random |
|---|:---:|:---:|:---:|
| **ViT-only Logistic Regression** | 768 | **0.4186** | Worse than random ($< 0.50$) |
| **ViT-only RBF-SVM** | 768 | **0.4035** | Worse than random ($< 0.50$) |
| **Feature-Fusion RBF-SVM** | 782 | **0.4688** | Worse than random ($< 0.50$) |
| **Feature-Fusion Logistic Regression** | 782 | **0.5372** | Near-random chance |
| **Scalar-only Logistic Regression** | 14 | **0.7221** | Statistically discriminative |

*The 768 ViT dimensions act as pure cross-domain noise under supervised learning, destroying the discriminative power of the 14 scalar features (AUC collapses from 0.7221 to 0.5372).*

---

### B. Setting A: Full Level 2 Universe (1,264 Frames)

Evaluating whether supervised classifiers can directly select keyframes from all 1,264 Level 2 candidate frames:

| Selection Protocol | Model | Candidates | TP | FP | FN | Precision | Recall | Micro-F1 | Reduction vs L2 |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Top-K Budget ($K=254$)** | **ViT-only Logistic Regression** | 254 | 23 | 231 | 103 | 0.0906 | 0.1825 | 0.1211 | 79.91% |
| **Top-K Budget ($K=254$)** | **ViT-only RBF-SVM** | 254 | 23 | 231 | 103 | 0.0906 | 0.1825 | 0.1211 | 79.91% |
| **Top-K Budget ($K=254$)** | **Feature-Fusion LogReg** | 254 | 26 | 228 | 100 | 0.1024 | 0.2063 | 0.1368 | 79.91% |
| **Top-K Budget ($K=254$)** | **Feature-Fusion RBF-SVM** | 254 | 23 | 231 | 103 | 0.0906 | 0.1825 | 0.1211 | 79.91% |
| **Top-K Budget ($K=254$)** | **Scalar-only LogReg** | 254 | **65** | 189 | 61 | **0.2559** | **0.5159** | **0.3421** | 79.91% |
| **Threshold ($P \ge 0.5$)** | ViT-only Logistic Regression | 819 | 69 | 750 | 57 | 0.0842 | 0.5476 | 0.1460 | 35.21% |
| **Threshold ($P \ge 0.5$)** | ViT-only RBF-SVM | 0 | 0 | 0 | 126 | 0.0000 | 0.0000 | 0.0000 | 100.0% |
| **Threshold ($P \ge 0.5$)** | Feature-Fusion LogReg | 524 | 57 | 467 | 69 | 0.1088 | 0.4524 | 0.1754 | 58.54% |
| **Threshold ($P \ge 0.5$)** | Feature-Fusion RBF-SVM | 0 | 0 | 0 | 126 | 0.0000 | 0.0000 | 0.0000 | 100.0% |
| **Threshold ($P \ge 0.5$)** | **Scalar-only LogReg** | 444 | **83** | 361 | 43 | 0.1869 | **0.6587** | **0.2912** | 64.87% |

---

### C. Setting B: $C_3$ Candidate Universe (529 Frames)

Evaluating whether supervised classifiers can rank/filter the 529 Level 3 candidates ($C_3$ ceiling = 99 GT):

| Selection Protocol | Model | Candidates | TP | FP | FN | Precision | Recall | Micro-F1 | Reduction vs L2 |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Top-K Budget ($K=254$)** | **ViT-only Logistic Regression** | 254 | 34 | 220 | 92 | 0.1339 | 0.2698 | 0.1789 | 79.91% |
| **Top-K Budget ($K=254$)** | **ViT-only RBF-SVM** | 254 | 27 | 227 | 99 | 0.1063 | 0.2143 | 0.1421 | 79.91% |
| **Top-K Budget ($K=254$)** | **Feature-Fusion LogReg** | 254 | 42 | 212 | 84 | 0.1654 | 0.3333 | 0.2211 | 79.91% |
| **Top-K Budget ($K=254$)** | **Feature-Fusion RBF-SVM** | 254 | 32 | 222 | 94 | 0.1260 | 0.2540 | 0.1684 | 79.91% |
| **Top-K Budget ($K=254$)** | **Scalar-only LogReg** | 254 | **65** | 189 | 61 | **0.2559** | **0.5159** | **0.3421** | 79.91% |
| **Threshold ($P \ge 0.5$)** | ViT-only Logistic Regression | 357 | 49 | 308 | 77 | 0.1373 | 0.3889 | 0.2029 | 71.76% |
| **Threshold ($P \ge 0.5$)** | ViT-only RBF-SVM | 0 | 0 | 0 | 126 | 0.0000 | 0.0000 | 0.0000 | 100.0% |
| **Threshold ($P \ge 0.5$)** | Feature-Fusion LogReg | 267 | 44 | 223 | 82 | 0.1648 | 0.3492 | 0.2239 | 78.88% |
| **Threshold ($P \ge 0.5$)** | Feature-Fusion RBF-SVM | 0 | 0 | 0 | 126 | 0.0000 | 0.0000 | 0.0000 | 100.0% |
| **Threshold ($P \ge 0.5$)** | **Scalar-only LogReg** | 379 | **80** | 299 | 46 | 0.2111 | **0.6349** | **0.3168** | 70.02% |

---

## 5. Matched-Budget Comparison: Classifiers vs E1 vs MMR ($K = 254$)

All methods evaluated at the exact same candidate budget of **$K = 254$ frames**:

| Method / Architecture | Input Universe | TP (of 126) | Precision | Recall | Micro-F1 | Reduction vs L2 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **MMR Baseline ($\lambda=0.6$, ViT Cosine)** | $C_3$ (529) | **78** | **0.3071** | **0.6190** | **0.4105** | 79.91% |
| **MMR Variant A ($\lambda=0.6$, Token Jaccard)** | $C_3$ (529) | **78** | **0.3071** | **0.6190** | **0.4105** | 79.91% |
| **E1 Production Baseline** | Full L2 (1264) | 66 | 0.2598 | 0.5238 | 0.3474 | 79.91% |
| **Scalar-only Logistic Regression** | Full L2 / $C_3$ | 65 | 0.2559 | 0.5159 | 0.3421 | 79.91% |
| **Feature-Fusion LogReg (ViT+Scalar)** | $C_3$ (529) | 42 | 0.1654 | 0.3333 | 0.2211 | 79.91% |
| **ViT-only Logistic Regression** | $C_3$ (529) | 34 | 0.1339 | 0.2698 | 0.1789 | 79.91% |
| **Feature-Fusion LogReg (ViT+Scalar)** | Full L2 (1264) | 26 | 0.1024 | 0.2063 | 0.1368 | 79.91% |
| **ViT-only Logistic Regression** | Full L2 (1264) | 23 | 0.0906 | 0.1825 | 0.1211 | 79.91% |
| **ViT-only RBF-SVM** | Full L2 (1264) | 23 | 0.0906 | 0.1825 | 0.1211 | 79.91% |

---

## 6. Per-Session Deep Dive at Budget $K = 254$

Format: `Selected / TP | Precision | Recall | F1`.

| Session Name | Total GT | E1 Baseline | MMR ($\lambda=0.6$) | Scalar-only LogReg | Feature-Fusion LogReg | ViT-only LogReg |
|---|:---:|---|---|---|---|---|
| **`slides_AA`** | 33 | 59 / 33<br>P:.56 R:1.0 F:.72 | **42 / 33<br>P:.79 R:1.0 F:.88** | 58 / 28<br>P:.48 R:.85 F:.62 | 18 / 4<br>P:.22 R:.12 F:.16 | 9 / 1<br>P:.11 R:.03 F:.05 |
| **`linear_algebra_session`**| 19 | 14 / 13<br>P:.93 R:.68 F:.79 | **14 / 14<br>P:1.0 R:.74 F:.85** | 7 / 7<br>P:1.0 R:.37 F:.54 | 9 / 9<br>P:1.0 R:.47 F:.64 | 4 / 4<br>P:1.0 R:.21 F:.35 |
| **`coding_test_frames`** | 4 | 5 / 0<br>P:.00 R:.00 F:.00 | **8 / 4<br>P:.50 R:1.0 F:.67** | 3 / 1<br>P:.33 R:.25 F:.29 | 12 / 4<br>P:.33 R:1.0 F:.50 | 15 / 4<br>P:.27 R:1.0 F:.42 |
| **`CODING_SESSION`** | 25 | 80 / 4<br>P:.05 R:.16 F:.08 | **105 / 10<br>P:.10 R:.40 F:.15** | 112 / 11<br>P:.10 R:.44 F:.18 | 123 / 11<br>P:.09 R:.44 F:.16 | 107 / 9<br>P:.08 R:.36 F:.15 |
| **`MATH-SESSION`** | 35 | 65 / 11<br>P:.17 R:.31 F:.22 | **57 / 11<br>P:.19 R:.31 F:.24** | 55 / 13<br>P:.24 R:.37 F:.33 | 57 / 9<br>P:.16 R:.26 F:.22 | 72 / 11<br>P:.15 R:.31 F:.23 |
| **`math_test_frames`** | 5 | 9 / 2<br>P:.22 R:.40 F:.29 | **18 / 4<br>P:.22 R:.80 F:.35** | 7 / 2<br>P:.29 R:.40 F:.36 | 21 / 3<br>P:.14 R:.60 F:.24 | 25 / 2<br>P:.08 R:.40 F:.14 |
| **`matrix-sesson`** | 5 | 22 / 3<br>P:.14 R:.60 F:.22 | 10 / 2<br>P:.20 R:.40 F:.27 | 12 / 3<br>P:.25 R:.60 F:.38 | 14 / 2<br>P:.14 R:.40 F:.22 | 22 / 3<br>P:.14 R:.60 F:.23 |

---

## 7. Critical Analysis: Why Supervised ViT Keyframe Classification Fails

### A. The Domain-Confounding Pathology
* In `slides_AA`, ViT-only selected only **9 frames** and retrieved **1 TP (3% recall)**.
* **Why**: The training folds for `slides_AA` consist of blackboards (`MATH-SESSION`, `linear_algebra_session`, `math_test_frames`), terminal shells (`CODING_SESSION`, `coding_test_frames`), and matrices. The classifier learned that high keyframe probability correlates with dark background pixel clusters, high contrast chalkboard strokes, or terminal line grids. When presented with clean, light-mode presentation slides, the model predicted posterior probabilities near zero ($P < 0.05$).

### B. High Dimensions vs Small Sample Size ($768 \gg 126$)
* Total positive training examples in any fold: $\sim 100$ frames.
* With 768 dimensions, the number of features exceeds positive training examples by 7.7x.
* The model overfits to individual camera angles, lighting conditions, and presenter positions, mistaking visual background layout for pedagogical utility.

### C. RBF-SVM Probability Saturation
* At threshold $P \ge 0.5$, both ViT-only and Feature-Fusion RBF-SVM selected **0 candidates**.
* In high-dimensional sparse space with severe class imbalance (9:1), the support vectors for the majority negative class surround the test points, pushing calibrated Platt probabilities uniformly below 0.50.

### D. Why Unsupervised MMR Outperforms Supervised Classifiers
* A keyframe is **not a visual object class** (like a "dog" or "car"). A keyframe is a **relative state in an evolving sequence**: it is a frame that introduces novel instructional information relative to preceding frames.
* Supervised frame classifiers attempt to learn a static template of what a keyframe looks like in pixel space, which is impossible across disparate educational domains.
* In contrast, **MMR and Submodular Selection evaluate relative marginal information gain within each sequence**, completely bypassing cross-domain visual shift.

---

## 8. Limitations & Final Recommendation

### Limitations:
1. **Sample Size**: 7 sessions and 126 GT keyframes are sufficient to demonstrate extreme distribution shift under LOSO-CV, but too small for deep supervised representation learning without severe overfitting.
2. **Frozen Features**: This study evaluated frozen off-the-shelf `ViT-B/16` embeddings without end-to-end task fine-tuning.

### Recommendation:
* **Discard supervised frame-level ViT classification**: Do not pursue frame-level supervised classifiers for educational keyframe selection. The feature space is too domain-confounded, and supervised models generalize poorly across educational formats.
* **Retain Unsupervised / Sequence-Relative Selection (MMR / Submodular)**: Continue developing Level 4 algorithms around relative marginal relevance and content-distance objectives (such as MMR-Diff), which operate invariantly across educational formats.
