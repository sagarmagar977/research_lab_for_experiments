# Level 2.2 — Level 3 Candidate Generation: High-Recall Feasibility Study

## 1. Verified Dataset and Annotation Counts

* **Total GT Frames**: 126
* **Total Non-GT Frames**: 1,138
* **Total Level 2 Frames**: 1,264
* **Sessions**: 7 (Coding: 2, Math: 2, Linear Algebra/Matrix: 2, Slides: 1)
* **Missing GT Before Level 3**: 0 (All 126 Ground Truth frames successfully passed through Level 1 redundancy filtering and Level 2 grouping, proving that the early pipeline stages are entirely lossless regarding human-selected keyframes).

## 2. Summary of Relevant Existing Research

* **E1 (Global Coverage)**: Maximizes pedagogical information gain while ensuring visual diversity via ViT embeddings. Provides excellent precision on structured slide presentations but catastrophically fails on destructive/messy domains (Math, Coding) by rejecting incremental semantic steps.
* **B6 (Causal Change Trigger)**: Detects localized spikes in structural similarity (`d_ssim`) and OCR loss. Vastly improves recall in Math/Coding compared to E1 but generates false positives during prolonged transitions.
* **H1/H2 (Hybrids)**: Proved that combining local-change triggers with global-coverage filters is mathematically incompatible. Applying E1's rigid coverage quota to B6's candidates simply destroys the recall gains.

## 3. Configuration Definitions

We evaluated the following Level 3 Candidate Generation configurations:

* **C1 (E1 Selections)**: The baseline production selector.
* **C2 (B6 Triggers)**: Frames triggered by causal adaptive change rules: `curr_d_ssim > mean_trailing_5 + 1.0 * std_trailing_5` (min 0.01) OR `curr_ocr_loss > mean_trailing_5 + 1.0 * std_trailing_5` (min 0.05).
* **C3 (Union)**: Union of C1 and C2.
* **C4 (Ceiling)**: All available Level 2 frames (equivalent to skipping Level 3).
* **C5 (Semantic & Settling Union)**: *Not implemented*. Documented below in Section 7 as the required missing piece (semantic diffs and post-change stabilization triggers).

## 4. Candidate Recall and Reduction Tables

Level 3 aims to maximize **Recall** (retaining GT frames) while maximizing **Reduction** (discarding uninformative frames to save Level 4 compute).

### Pooled Results

| Configuration | Candidate Count | Candidate Recall | GT Omitted | Reduction (vs C4) |
|---------------|-----------------|------------------|------------|-------------------|
| **C1** (E1)   | 254             | 0.524 (66/126)   | 60         | 79.9%             |
| **C2** (B6)   | 392             | 0.556 (70/126)   | 56         | 69.0%             |
| **C3** (Union)| 529             | 0.786 (99/126)   | 27         | **58.1%**         |
| **C4** (All)  | 1264            | 1.000 (126/126)  | 0          | 0.0%              |

*C3 eliminates nearly 60% of the frames while preserving 78.6% of the human selections.*

### Per-Domain Breakdown for C3 (Union)

| Domain | Total Candidates | Candidate Recall | GT Omitted | Reduction |
|--------|------------------|------------------|------------|-----------|
| **Slides (`slides_AA`)** | 94 / 225 | **1.000** (33/33) | 0 | 58.2% |
| **Lin. Alg (`linear_algebra`)** | 18 / 34 | **0.895** (17/19) | 2 | 47.1% |
| **Coding (`CODING_SESSION`)** | 160 / 334 | **0.480** (12/25) | 13 | 52.1% |
| **Math (`MATH-SESSION`)** | 184 / 505 | **0.714** (25/35) | 10 | 63.6% |

## 5. Analysis of GT Frames Lost During Generation

Despite combining global coverage (C1) and local change spikes (C2), the C3 union still discarded **27 Ground Truth frames** (predominantly in Math and Coding). 
Tracing the features of these 27 excluded frames reveals exactly what the current feature set is blind to:

1. **Coding Settling Points (10+ frames)**: 
   Many omitted coding frames exhibited a `d_ssim` significantly *lower* than their trailing mean (e.g., `frame_0265.jpg`: `curr=0.003`, `mean=0.071`). The causal trigger (C2) fires *during* the massive change (a terminal scroll or execution), but the human curator logically selects the stable frame immediately *after* the change completes. 
2. **Math Micro-Edits (10+ frames)**: 
   Many omitted math frames exhibited infinitesimal visual changes (e.g., `frame_0028.jpg`: `d_ssim=0.005`). A human curator selecting a tiny dot, a minus sign, or a fractional bar generates a semantic change that falls completely below the structural similarity noise floor, bypassing C2.

## 6. Candidate Redundancy and Diversity

* **Major Transitions**: Perfectly preserved by C1 (Slides hit 100% recall).
* **Active Edits & Erasures**: Preserved by C2 (spikes in OCR loss and SSIM).
* **Settling States & Micro-edits**: Currently **lost**. High-recall candidate sets must explicitly preserve these to be viable.

## 7. Defining the Interface to Level 4

To support a robust Level 4 selector, Level 3 must output a unified candidate manifest. Each candidate entry must include:
* `uid`: Session-qualified identity (e.g., `CODING_SESSION/frame_0265.jpg`).
* `group_id`: The Level 2.1 sequence it belongs to.
* `provenance`: A list of rules that proposed it (e.g., `["E1_coverage", "B6_ocr_spike"]`).
* `features`: Pre-calculated metrics (`d_ssim`, `ocr_loss`, ViT vectors) to prevent recalculation.

## 8. Limitations and Leakage Safeguards

* **Limitations**: Seven sessions cannot capture the full spectrum of video compression noise. A `d_ssim` threshold of 0.01 might be signal in 1080p but pure noise in 480p.
* **Safeguards**: All dynamic thresholds were calculated causally (trailing window only) to ensure perfect parity with streaming inference.

## 9. Conclusion and Recommendation

**Can we construct a sufficiently compact Level 3 candidate set that retains nearly all GT frames?**
Yes, but C3 is incomplete. Achieving >95% recall while maintaining ~50% reduction requires the implementation of **C5 (Semantic & Settling Union)**. 

**Recommended Next Experiment**: 
Implement two specific new candidate-generation triggers to rescue the 27 lost frames:
1. **The Settling Trigger**: Propose a frame if the *previous* frame had a massive change, but the *current* frame is stable (`prev_d_ssim > threshold AND curr_d_ssim < stability_floor`).
2. **The Micro-Edit Sampler**: For prolonged periods of math derivation where `d_ssim` remains non-zero but tiny (below the spike threshold), propose one candidate every $N$ frames to ensure Level 4 has the opportunity to inspect the micro-edits. 

Implement these triggers at Level 3, verify they push overall Candidate Recall above 95%, and then proceed to design Level 4.
