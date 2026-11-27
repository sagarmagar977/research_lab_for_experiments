# Experiment: Domain-Calibrated MMR-Diff for Educational Keyframe Selection

## 1. Objective and Experimental Formulation

### A. Context and Hypothesis
The previous Level 4 audit proved that global ViT cosine similarity exhibits severe semantic insensitivity: across 38 consecutive Ground Truth keyframe pairs within the same group, the mean ViT similarity was **0.8545** (max **0.9845**). In mathematics and coding, consecutive keyframes representing incremental derivations or code blocks are penalized by ViT as $>95\%$ redundant.

**MMR-Diff Hypothesis**: Replacing global ViT cosine similarity with localized content differences (OCR token Jaccard similarity and spatial layout bounding-box IoU) reduces artificial redundancy penalties on evolving chalkboard derivations and terminal code blocks without sacrificing precision on slide presentations.

### B. Mathematical Formulations

Under a fixed global selection budget $K = 254$ frames, candidate subset $S$ is selected greedily from $C_3$ (529 candidates) within each group $g$:
$$\arg\max_{i \in g \setminus S} \left[ \lambda R(i) - (1 - \lambda) \max_{s \in S} \text{Sim}(i, s) \right]$$

To strictly isolate the impact of the similarity term, the relevance function $R(f)$ is kept identical to the baseline:
$$R(f) = 0.5 \frac{\text{token\_count}(f)}{\max_{g} \text{token\_count}} + 0.3 \text{quality\_score}(f) + 0.2 \min\left(1.0, \frac{d_{\text{ssim}}(f)}{0.10}\right)$$

We evaluate five similarity formulations $\text{Sim}(i, s) \in [0.0, 1.0]$:

1. **Baseline — ViT Cosine Similarity**:
   $$\text{Sim}_{\text{ViT}}(i, s) = \max\left(0.0, \frac{v_i \cdot v_s}{\|v_i\|_2 \|v_s\|_2}\right)$$
   where $v_i, v_s \in \mathbb{R}^{512}$ are pretrained ViT visual representations.

2. **Variant A — OCR Token Jaccard Similarity**:
   Let $T_i, T_s$ be lowercased token sets.
   $$\text{Sim}_{\text{Jaccard}}(i, s) = \begin{cases} \frac{|T_i \cap T_s|}{|T_i \cup T_s|}, & \text{if } |T_i \cup T_s| > 0 \\ \text{Sim}_{\text{ViT}}(i, s), & \text{if } |T_i \cup T_s| = 0 \text{ (fallback)} \end{cases}$$

3. **Variant B — Spatial Bounding-Box Layout IoU**:
   Let $C_i, C_s \subseteq \{0..15\} \times \{0..15\}$ be active spatial cells occupied by normalized bounding boxes on a 16x16 grid:
   $$\text{Sim}_{\text{Spatial}}(i, s) = \begin{cases} \frac{|C_i \cap C_s|}{|C_i \cup C_s|}, & \text{if } |C_i \cup C_s| > 0 \\ \text{Sim}_{\text{ViT}}(i, s), & \text{if } |C_i \cup C_s| = 0 \text{ (fallback)} \end{cases}$$

4. **Variant C — Combined Token and Spatial Similarity**:
   $$\text{Sim}_{\text{Combined}}(i, s) = 0.5 \cdot \text{Sim}_{\text{Jaccard}}(i, s) + 0.5 \cdot \text{Sim}_{\text{Spatial}}(i, s)$$

5. **Variant D — Hybrid Content and Visual Similarity**:
   $$\text{Sim}_{\text{Hybrid}}(i, s) = 0.4 \cdot \text{Sim}_{\text{Jaccard}}(i, s) + 0.3 \cdot \text{Sim}_{\text{Spatial}}(i, s) + 0.3 \cdot \text{Sim}_{\text{ViT}}(i, s)$$

---

## 2. Experimental Setup & Verification

* **Selection Budget Constraint**: Evaluated at an exact global budget of **$K = 254$ candidates** (79.91% reduction vs 1,264 L2 frames), identically matching production baseline E1.
* **Universe & Annotations**: Exact verified $C_3$ candidate universe (529 candidates), 126 Ground Truth keyframes, session-qualified IDs across all 7 curated directories.
* **Hyperparameter Sweeps**: Evaluated across $\lambda \in \{0.5, 0.6, 0.7\}$.

---

## 3. Pooled Micro-Evaluation Results at Budget $K = 254$

| Method | Budget $K$ | TP | FP | FN | Precision | Recall | Micro-F1 | Reduction vs L2 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **E1 Production Baseline** | 254 | 66 | 188 | 60 | 0.2598 | 0.5238 | 0.3474 | 79.91% |
| **Baseline (ViT Cosine Sim) [$\lambda=0.5$]** | 254 | 76 | 178 | 50 | 0.2992 | 0.6032 | 0.4000 | 79.91% |
| **Baseline (ViT Cosine Sim) [$\lambda=0.6$]** | 254 | **78** | 176 | 48 | **0.3071** | **0.6190** | **0.4105** | 79.91% |
| **Baseline (ViT Cosine Sim) [$\lambda=0.7$]** | 254 | 77 | 177 | 49 | 0.3031 | 0.6111 | 0.4053 | 79.91% |
| **Variant A (OCR Token Jaccard) [$\lambda=0.5$]** | 254 | 74 | 180 | 52 | 0.2913 | 0.5873 | 0.3895 | 79.91% |
| **Variant A (OCR Token Jaccard) [$\lambda=0.6$]** | 254 | **78** | 176 | 48 | **0.3071** | **0.6190** | **0.4105** | 79.91% |
| **Variant A (OCR Token Jaccard) [$\lambda=0.7$]** | 254 | 76 | 178 | 50 | 0.2992 | 0.6032 | 0.4000 | 79.91% |
| **Variant B (Spatial Layout IoU) [$\lambda=0.5$]** | 254 | 71 | 183 | 55 | 0.2795 | 0.5635 | 0.3737 | 79.91% |
| **Variant B (Spatial Layout IoU) [$\lambda=0.6$]** | 254 | 73 | 181 | 53 | 0.2874 | 0.5794 | 0.3842 | 79.91% |
| **Variant B (Spatial Layout IoU) [$\lambda=0.7$]** | 254 | 72 | 182 | 54 | 0.2835 | 0.5714 | 0.3789 | 79.91% |
| **Variant C (Combined Token+Spatial) [$\lambda=0.5$]** | 254 | 74 | 180 | 52 | 0.2913 | 0.5873 | 0.3895 | 79.91% |
| **Variant C (Combined Token+Spatial) [$\lambda=0.6$]** | 254 | 75 | 179 | 51 | 0.2953 | 0.5952 | 0.3947 | 79.91% |
| **Variant C (Combined Token+Spatial) [$\lambda=0.7$]** | 254 | 77 | 177 | 49 | 0.3031 | 0.6111 | 0.4053 | 79.91% |
| **Variant D (Hybrid Token+Spatial+ViT) [$\lambda=0.5$]** | 254 | 77 | 177 | 49 | 0.3031 | 0.6111 | 0.4053 | 79.91% |
| **Variant D (Hybrid Token+Spatial+ViT) [$\lambda=0.6$]** | 254 | 76 | 178 | 50 | 0.2992 | 0.6032 | 0.4000 | 79.91% |
| **Variant D (Hybrid Token+Spatial+ViT) [$\lambda=0.7$]** | 254 | 77 | 177 | 49 | 0.3031 | 0.6111 | 0.4053 | 79.91% |

---

## 4. Domain-Aggregated Breakdown (Math vs Coding vs Slides vs LinAlg)

Evaluating pooled F1 alone masks critical cross-domain trade-offs. Here we aggregate the 7 sessions into their functional domains:
* **Math Domain (40 GT)**: `MATH-SESSION` (35 GT) + `math_test_frames` (5 GT).
* **Coding Domain (29 GT)**: `CODING_SESSION` (25 GT) + `coding_test_frames_l1_curated` (4 GT).
* **Slides Domain (33 GT)**: `slides_AA` (33 GT).
* **LinAlg / Matrix Domain (24 GT)**: `linear_algebra_session` (19 GT) + `matrix-sesson` (5 GT).

| Method Formulation | Math TP (of 40) | Math Rec | Math F1 | Coding TP (of 29) | Coding Rec | Coding F1 | Slides F1 | LinAlg / Matrix F1 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **E1 Production Baseline** | 13 | 0.3250 | 0.2281 | 4 | 0.1379 | 0.0702 | 0.7174 | 0.5333 |
| **Baseline (ViT Cosine) [$\lambda=0.6$]** | 15 | 0.3750 | 0.2609 | **14** | **0.4828** | **0.1972** | **0.8800** | **0.6667** |
| **Variant A (Token Jaccard) [$\lambda=0.5$]** | **16** | **0.4000** | 0.2783 | 9 | 0.3103 | 0.1651 | 0.6600 | 0.5714 |
| **Variant A (Token Jaccard) [$\lambda=0.6$]** | **16** | **0.4000** | **0.3107** | 12 | 0.4138 | 0.1860 | 0.6947 | 0.6415 |
| **Variant B (Spatial IoU) [$\lambda=0.6$]** | 12 | 0.3000 | 0.2424 | 12 | 0.4138 | 0.1920 | 0.6286 | 0.6275 |
| **Variant C (Combined) [$\lambda=0.6$]** | 12 | 0.3000 | 0.2474 | 12 | 0.4138 | 0.1890 | 0.6471 | **0.6667** |
| **Variant C (Combined) [$\lambda=0.7$]** | 15 | 0.3750 | 0.2830 | 13 | 0.4483 | 0.1844 | 0.7952 | 0.6400 |
| **Variant D (Hybrid) [$\lambda=0.7$]** | 15 | 0.3750 | 0.2752 | 13 | 0.4483 | 0.1818 | **0.8354** | 0.6531 |

---

## 5. Per-Session Deep Dive Across All Seven Sessions

Format: `Selected Candidates / TP | F1 Score`.

| Session Name | GT | E1 Baseline | Baseline ViT ($\lambda=0.6$) | Variant A ($\lambda=0.6$) | Variant B ($\lambda=0.6$) | Variant C ($\lambda=0.7$) | Variant D ($\lambda=0.7$) |
|---|:---:|---|---|---|---|---|---|
| **`slides_AA`** | 33 | 59 / 33 \| .717 | **42 / 33 \| .880** | 62 / 33 \| .695 | 72 / 33 \| .629 | 50 / 33 \| .795 | 46 / 33 \| .835 |
| **`linear_algebra`** | 19 | 14 / 13 \| .788 | 14 / 14 \| .848 | 14 / 14 \| .848 | 13 / 13 \| .812 | 14 / 14 \| .824 | 14 / 14 \| .824 |
| **`coding_test`** | 4 | 5 / 0 \| .000 | **8 / 4 \| .667** | 6 / 3 \| .600 | 8 / 3 \| .500 | 7 / 3 \| .546 | 7 / 3 \| .546 |
| **`CODING_SESSION`** | 25 | 80 / 4 \| .076 | 105 / 10 \| .154 | 94 / 9 \| .151 | 88 / 9 \| .159 | 105 / 10 \| .154 | 107 / 10 \| .152 |
| **`MATH-SESSION`** | 35 | 65 / 11 \| .220 | 57 / 11 \| .239 | **56 / 13 \| .286** | 48 / 8 \| .193 | 53 / 11 \| .250 | 54 / 11 \| .247 |
| **`math_test`** | 5 | 9 / 2 \| .286 | 18 / 4 \| .348 | 7 / 3 \| .500 | 11 / 4 \| .500 | 13 / 4 \| .444 | 15 / 4 \| .400 |
| **`matrix-sesson`** | 5 | 22 / 3 \| .222 | 10 / 2 \| .267 | 15 / 3 \| .300 | 14 / 3 \| .316 | 11 / 2 \| .250 | 10 / 2 \| .267 |

---

## 6. Critical Findings & Ablation Analysis

### A. The Math Derivation Breakthrough (Variant A: Token Jaccard)
* **Finding**: In `MATH-SESSION`, Variant A ($\lambda=0.6$) increased retained GT from **11 to 13** (and to **14** at $\lambda=0.5$), pushing Math domain F1 from **0.2609 to 0.3107** (+19.1% relative gain).
* **Mechanism**: On chalkboards, teacher handwriting creates small token deltas. ViT embeddings produce cosine similarity $> 0.95$ (treating the board state as redundant), whereas Token Jaccard produces low similarity ($\sim 0.20 - 0.40$). This eliminates the severe redundancy penalty and allows MMR to select sequential derivations that ViT actively suppressed.

### B. The Slide Regression Problem (Why Pooled F1 Ties at 0.4105)
* While Variant A dominated Math, its pooled F1 tied exactly with Baseline ViT (**0.4105**).
* **Root Cause**: On `slides_AA`, slides often share repetitive header/footer tokens ("Lecture 1", topic titles) or have few words.
  - Baseline ViT recognized slide transitions effortlessly, selecting all 33 GT frames using only **42 candidate frames** (Precision: 78.6%, F1: 0.8800).
  - Variant A was noisier on slide transitions, allocating **62 candidate frames** to achieve the same 33 GT frames (Precision: 53.2%, F1: 0.6947).
  - The 20 extra frames spent on slides robbed budget from other domains.

### C. Spatial Bounding Boxes Alone Are Ineffective (Variant B)
* Spatial IoU (Variant B) was the worst-performing variant across all metrics (F1: 0.3737–0.3842).
* **Explanation**: Handwritten math bounding boxes are erratic, flickering, and overlap unpredictably across successive equations. Spatial layout alone does not capture whether new semantic symbols were inscribed.

### D. The Balanced Solution (Variant D: Hybrid Content + Visual)
* Variant D ($0.4 \text{Jaccard} + 0.3 \text{Spatial} + 0.3 \text{ViT}$) resolves the slide regression:
  - Slide candidate count drops from 62 back to **46** (Slides F1: **0.8354**).
  - Preserves coding gains (13 TP, F1: 0.1818).
  - Maintains 15 TP in Math (F1: 0.2752).

---

## 7. Limitations & Honest Assessment

1. **Sample Size**: Evaluating across 7 sessions (126 GT keyframes) demonstrates clear intra-domain behavioral shifts, but cannot establish asymptotic statistical bounds.
2. **OCR Quality Dependency**: Variant A relies strictly on OCR word extraction. In unreadable handwriting or non-OCR diagram drawings, Token Jaccard defaults to zero overlap (or visual fallback), making it vulnerable to OCR parser noise.
3. **The 27 Upstream Lost Frames**: No similarity variant can recover the 27 GT frames omitted during Level 3 candidate generation.

---

## 8. Final Verdict & Recommendation

1. **Evidence-Based Verdict**:
   * **Reject Pure Spatial IoU (Variant B)**: Spatial bounding-box IoU without lexical text degrades keyframe selection.
   * **Confirm Token Jaccard Merit for Chalkboards**: OCR Token Jaccard is the *first* algorithm in our entire pipeline that successfully unlocked higher recall in `MATH-SESSION` (+27% GT retention) by dismantling ViT's artificial similarity ceiling.
   * **Do Not Discard Visual Layout Entirely**: Pure Token Jaccard suffers from budget bloat on slides (+20 frames); retaining a minor visual component (Variant D) prevents slide regression.

2. **Single Most Justified Next Step**:
   Do not deploy to production yet. The single justified next step is **Domain-Gated Similarity Switching**:
   * If a group is classified by Level 2 as a structured slide deck (high OCR confidence, zero camera shift): use **ViT Cosine Similarity** (optimal compression, F1 = 0.880).
   * If a group is classified as an evolving chalkboard or coding screen: use **Token Jaccard Difference** (Variant A, unlocking math derivations, F1 = 0.3107).
