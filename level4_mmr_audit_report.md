# Level 4 — MMR Keyframe Selection Audit Report

## 1. Candidate Universe and Annotation Integrity Audit

* **Universe Consistency**: Verified across all methods. Exactly **529 candidates** in $C_3 = E1 \cup B6$ extracted from **1,264 Level 2 candidate frames** across **62 Level 2 groups** in 7 sessions.
* **Ground Truth (GT)**: Exactly **126 Ground Truth keyframes** verified from session CSVs. Retained in $C_3$: **99 / 126** (78.57% hard ceiling). Missing before Level 4: **27 / 126** (21.43%).
* **Collision Check**: Verified. All candidate and GT identities are session-qualified (`session_id/frame_xxxx.jpg`). No namespace collisions exist.
* **Metric Calculation**: Verified. Standard pooled micro-metrics ($TP, FP, FN$, precision, recall, F1) computed uniformly against the total 126 GT universe.

---

## 2. Reproduction of MMR Results & Threshold Degeneracy Analysis

### A. Exact Numeric Reproduction

All reported MMR configurations were re-executed and reproduced to 4 decimal places:

| Formulation | Candidates | TP | FP | FN | Precision | Recall | F1 | Reduction vs L2 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **MMR ($\lambda=0.5, \theta=0.0$)** | 65 | 45 | 20 | 81 | 0.6923 | 0.3571 | **0.4712** | 94.86% |
| **MMR ($\lambda=0.5, \theta=0.1$)** | 62 | 44 | 18 | 82 | 0.7097 | 0.3492 | 0.4681 | 95.09% |
| **MMR ($\lambda=0.5, \theta=0.2$)** | 62 | 44 | 18 | 82 | 0.7097 | 0.3492 | 0.4681 | 95.09% |
| **MMR ($\lambda=0.6, \theta=0.0$)** | 214 | 73 | 141 | 53 | 0.3411 | 0.5794 | **0.4294** | 83.07% |
| **MMR ($\lambda=0.6, \theta=0.1$)** | 85 | 47 | 38 | 79 | 0.5529 | 0.3730 | 0.4455 | 93.28% |
| **MMR ($\lambda=0.6, \theta=0.2$)** | 62 | 44 | 18 | 82 | 0.7097 | 0.3492 | 0.4681 | 95.09% |
| **MMR ($\lambda=0.7, \theta=0.0$)** | 397 | 90 | 307 | 36 | 0.2267 | 0.7143 | 0.3442 | 68.59% |
| **MMR ($\lambda=0.7, \theta=0.1$)** | 279 | 78 | 201 | 48 | 0.2796 | 0.6190 | 0.3852 | 77.93% |
| **MMR ($\lambda=0.7, \theta=0.2$)** | 156 | 63 | 93 | 63 | 0.4038 | 0.5000 | 0.4468 | 87.66% |

### B. The 62-Candidate Degeneracy Bug

Notice that `MMR (lambda=0.5, thresh=0.1)`, `MMR (lambda=0.5, thresh=0.2)`, and `MMR (lambda=0.6, thresh=0.2)` all output **exactly 62 candidates**.
* **Reason**: Across the 7 curated sessions, there are **exactly 62 Level 2 groups**.
* **Mathematical Mechanism**:
  1. MMR step 1 unconditionally selects candidate $f_1 = \arg\max_{f \in g} R(f)$ (1 frame per group).
  2. For candidate $i \neq f_1$, the marginal MMR score is:
     $$\text{MMR}(i) = \lambda R(i) - (1 - \lambda) \text{Sim}(i, f_1)$$
  3. Measured intra-group ViT cosine similarity: **Mean = 0.8463, Median = 0.8944, with 47.5% of pairs $> 0.90$**.
  4. At $\lambda = 0.5$: $(1 - \lambda) \text{Sim} \approx 0.5 \times 0.89 = 0.445$. Since $R(i) \le 1.0$, $\lambda R(i) \le 0.50$.
  5. The distribution of second-frame MMR scores at $\lambda=0.5$ has **Maximum = 0.0349, Median = -0.1577**.
  6. Consequently, for any threshold $\theta \ge 0.05$, **no second frame in any of the 62 groups ever meets the threshold**. The algorithm degenerates into selecting **strictly 1 frame per group**.

---

## 3. Methodological Audit: Leakage, Lookahead, and Metric Flaws

### A. Future-Frame Leakage in Relevance Normalization
In `evaluate_level4_methods.py` (line 298):
```python
max_tok = max(r['token_count'] for r in grp_recs) or 1
norm_tok = r['token_count'] / max_tok
```
* **Vulnerability**: `max_tok` is computed over all candidate frames in the group $g$, including future frames that have not yet occurred.
* **Empirical Impact**: When replaced with strictly causal running normalization (`running_max_tok` up to current frame $t$), candidate count at $(\lambda=0.6, \theta=0.0)$ increases from 214 to 358 (Recall: 63.49%, F1 drops from 0.4294 to 0.3306). Early low-token frames receive an inflated $norm\_tok = 1.0$ before the group maximum is discovered.
* **Resolution**: If Level 4 operates as a post-grouping segment selector (after Level 2 marks a group boundary), group-level max is admissible. If Level 4 is causal, a fixed scale ($T_{\text{scale}} = 100$) must be used, which achieves F1 = 0.4291 without lookahead.

### B. Optimization Metric Distortion (The `slides_AA` Skew)
* `MMR (lambda=0.5, thresh=0.0)` appears to be the "best" method on pooled F1 (**0.4712**).
* **Reality**: This performance is an artifact of `slides_AA`. In `slides_AA`, each group is a static slide with 1 ground-truth frame. MMR ($\lambda=0.5$) picked 33 frames total and scored **32 / 33 TP (Precision: 96.97%, F1: 0.9697)**.
* In destructive and iterative domains:
  - `CODING_SESSION`: Selected 11 frames, **0 TP (Recall: 0.0%)**.
  - `MATH-SESSION`: Selected 10 frames, **4 TP (Recall: 11.4%)**.
* **Declaring MMR ($\lambda=0.5$) "superior" based on pooled F1 is scientifically invalid**: it completely fails on chalkboards and coding terminals.

---

## 4. Fair Comparison at Equal Candidate Budget ($K = 254$)

To eliminate threshold-tuning bias, we evaluated MMR against the production baseline E1 under an identical global budget constraint (**$K = 254$ candidates**, exactly matching E1's output size):

### A. Pooled Micro-Metrics at Budget $K = 254$

| Selector | Budget $K$ | TP | FP | FN | Precision | Recall | Micro-F1 | Reduction vs L2 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **E1 Production Baseline** | 254 | 66 | 188 | 60 | 0.2598 | 0.5238 | 0.3474 | 79.91% |
| **MMR Global Top-254 ($\lambda=0.5$)** | 254 | 76 | 178 | 50 | 0.2992 | 0.6032 | 0.4000 | 79.91% |
| **MMR Global Top-254 ($\lambda=0.6$)** | 254 | **78** | 176 | 48 | **0.3071** | **0.6190** | **0.4105** | 79.91% |
| **MMR Global Top-254 ($\lambda=0.7$)** | 254 | 77 | 177 | 49 | 0.3031 | 0.6111 | 0.4053 | 79.91% |
| **$C_3$ Pass-through (All Candidates)** | 529 | 99 | 430 | 27 | 0.1871 | 0.7857 | 0.3023 | 58.15% |

*At an identical budget of 254 frames, MMR ($\lambda=0.6$) recovers 12 additional Ground Truth keyframes (+18.2% relative recall gain) and increases precision from 25.98% to 30.71%.*

### B. Per-Session Breakdown at Equal Budget ($K = 254$)

Format: `Candidates / TP | Precision | Recall | F1`.

| Session Name | GT Count | E1 Baseline ($K=254$) | MMR Global ($K=254, \lambda=0.6$) | $C_3$ Pass-through ($K=529$) |
|---|:---:|---|---|---|
| **`slides_AA`** | 33 | 59 / 33 \| P:.559 R:1.00 F:.717 | **42 / 33 \| P:.786 R:1.00 F:.880** | 94 / 33 \| P:.351 R:1.00 F:.520 |
| **`linear_algebra`** | 19 | 14 / 13 \| P:.929 R:.684 F:.788 | **14 / 14 \| P:1.00 R:.737 F:.848** | 18 / 17 \| P:.944 R:.895 F:.919 |
| **`coding_test`** | 4 | 5 / 0 \| P:.000 R:.000 F:.000 | **8 / 4 \| P:.500 R:1.00 F:.667** | 18 / 4 \| P:.222 R:1.00 F:.364 |
| **`CODING_SESSION`** | 25 | 80 / 4 \| P:.050 R:.160 F:.076 | **105 / 10 \| P:.095 R:.400 F:.154** | 160 / 12 \| P:.075 R:.480 F:.130 |
| **`MATH-SESSION`** | 35 | 65 / 11 \| P:.169 R:.314 F:.220 | **57 / 11 \| P:.193 R:.314 F:.239** | 184 / 25 \| P:.136 R:.714 F:.228 |
| **`math_test`** | 5 | 9 / 2 \| P:.222 R:.400 F:.286 | **18 / 4 \| P:.222 R:.800 F:.348** | 28 / 4 \| P:.143 R:.800 F:.242 |
| **`matrix-sesson`** | 5 | 22 / 3 \| P:.136 R:.600 F:.222 | 10 / 2 \| P:.200 R:.400 F:.267 | 27 / 4 \| P:.148 R:.800 F:.250 |

---

## 5. Do MMR Terms Actually Represent Educational Information?

### A. The Relevance Term $R(f) = 0.5 \cdot \text{NormTokens} + 0.3 \cdot \text{Quality} + 0.2 \cdot \min(1.0, \frac{d_{\text{ssim}}}{0.10})$
1. **OCR Token Bias**: Chalkboard formulas contain few recognized words (10–30), whereas slides and code editors contain hundreds. OCR token count acts as a strong domain bias rather than an intra-domain quality metric.
2. **Quality Score Clustering**: In `quality_cache.json`, frame quality scores have a standard deviation $< 0.05$ (nearly all frames fall between 0.88 and 0.98). It functions as a static baseline offset of $+0.27$, not an informative discriminator.
3. **SSIM Transition Timing Flaw**: $d_{\text{ssim}}$ peaks *during* movement (scrolling or hand waving), not on the settled educational keyframe. Adding $d_{\text{ssim}}$ directly into relevance rewards transient motion frames unless coupled with stabilization evidence.

### B. The Similarity Term: The ViT Cosine Distance Pathology
We audited the actual ViT cosine similarities between consecutive human-selected Ground Truth keyframes within the same group:
* **Total consecutive GT pairs in same group**: 38 pairs.
* **Mean Cosine Similarity**: **0.8545** (Median: **0.8726**, Max: **0.9845**).
* **Specific Examples**:
  - `CODING_SESSION`: `frame_0333.jpg` $\rightarrow$ `frame_0339.jpg`: **ViT Sim = 0.9762**
  - `CODING_SESSION`: `frame_0418.jpg` $\rightarrow$ `frame_0427.jpg`: **ViT Sim = 0.9599**
  - `MATH-SESSION`: `frame_0381.jpg` $\rightarrow$ `frame_0386.jpg`: **ViT Sim = 0.9810**
  - `MATH-SESSION`: `frame_0386.jpg` $\rightarrow$ `frame_0399.jpg`: **ViT Sim = 0.9650**
  - `MATH-SESSION`: `frame_0091.jpg` $\rightarrow$ `frame_0096.jpg`: **ViT Sim = 0.9512**

**Core Failure Mechanism**:
Human curators select consecutive keyframes representing sequential mathematical lines or code block modifications. Because global ViT embeddings capture macro room layout (camera perspective, blackboard borders, IDE background), the two frames have $> 0.95$ cosine similarity.
In MMR, $(1 - \lambda) \text{Sim}(i, j)$ penalizes the second frame by $\sim 0.45$. **MMR mathematically interprets a legitimate new equation or code step as 95% redundant noise.**

---

## 6. Audit Verdict

1. **MMR is not universally superior**: Its apparent dominance at $\lambda=0.5$ is a statistical artifact of `slides_AA` combined with threshold degeneracy.
2. **However, at equal budget ($K=254$), MMR ($\lambda=0.6$) is strictly superior to E1**:
   - Captures 78 GT frames vs E1's 66 GT frames (+12 GT keyframes).
   - Improves precision from 25.98% to 30.71%.
   - Recovers coding sessions where E1 achieved 0% recall.
3. **The Shared Blindspot (Math Derivations)**:
   Neither E1 (multiset saturation) nor MMR (ViT diversity penalty) can adequately extract sequential math derivations where visual similarity is $> 0.95$ and OCR token gain is minimal. Both methods achieve only 11 / 35 GT on `MATH-SESSION` at budget 254.

---

## 7. Single Most Justified Next Experiment

**Do not deploy MMR into production or implement ad-hoc transition rules.**

The single most justified next experiment is:
**"Domain-Calibrated MMR with Text-Difference Similarity (MMR-Diff)"**:
1. **Replace ViT Cosine Similarity with OCR Set Intersection (Jaccard Distance) + SSIM Difference**:
   Replace generic ViT embedding similarity with local character/token difference and structural difference within the inscribed area. This prevents macro-background invariance from penalizing sequential mathematical steps and code updates that share identical room layouts.
2. **Benchmark MMR-Diff directly against MMR and E1 on `MATH-SESSION` and `CODING_SESSION` at fixed budget $K=254$**, measuring whether intermediate derivations can be retained without inflating candidate counts on static slides.
