# Level 2.2 — Hybrid Selector Feasibility Study

**Objective**: Determine whether a hybrid approach combining causal visual-change triggers (B6) with E1's diversity and quality filters can achieve high recall in messy domains while preserving precision in structured domains.

## 1. Audit and Corrections of Previous Results

In the previous baseline run, E1 was evaluated without its ViT embedding diversity and quality score caches loaded, reducing it to a pure coverage selector. We have corrected this. 
With ViT and Quality maps loaded, E1's performance on the full dataset improves (F1=0.347, TP=66), but the core finding remains identical: E1 still heavily suppresses recall in messy domains. 
* In `MATH-SESSION`, B6 retrieves 18 GT frames compared to E1's 11. 
* In `coding_test_frames`, B6 retrieves 4 GT frames compared to E1's 0. 

All 126 GT frames were confirmed unique via session-qualified paths.

## 2. Definition of Hybrid Candidates

* **H1 (Trigger then filter)**: Evaluates the group using the causal adaptive `d_ssim`/`ocr_loss` trigger (B6). Only frames that pass the trigger are provided to E1 as the candidate universe. E1 then applies its standard coverage, quality, and ViT diversity gating to prune the triggered frames.
* **H2 (E1 plus change rescue)**: Runs E1 normally on the full group. Then, identifies frames that passed the causal B6 trigger but were *not* selected by E1. If a triggered frame provides marginal information gain (`raw_info_gain > epsilon_info`) relative to the frames E1 already selected, it is rescued and added to the output.

## 3. Evaluation Protocol

We utilized Leave-One-Session-Out (LOSO) cross-validation to tune the B6 causal trigger parameters (`z_d`, `min_d`, `z_o`, `min_o`).
* **Folds**: 7 folds (tuning on 6 sessions, testing on 1).
* **Metrics**: Per-session precision, recall, F1, TP, FP, FN, and pooled micro-averages.

## 4. Fold-Level and Pooled Results

### Pooled (Micro) Results
| Model | Precision | Recall | F1 Score | TP | FP | FN |
|-------|-----------|--------|----------|----|----|----|
| **B6 (Causal Trigger)** | 0.202 | **0.516** | 0.291 | **65** | 256 | 61 |
| **E1 (Production)** | 0.260 | 0.524 | **0.347** | 66 | **188** | 60 |
| **H1 (Trigger + Filter)** | **0.268** | 0.357 | 0.306 | 45 | 123 | 81 |
| **H2 (E1 + Rescue)** | 0.256 | 0.524 | 0.344 | 66 | 192 | 60 |

*(Note: E1 matches B6's overall recall solely because it dominates the `slides_AA` domain. B6 still vastly outperforms E1's recall in Math and Coding).*

### Key Session Breakdowns (Recall Failures)
* **`MATH-SESSION`**: B6 (TP=18) | E1 (TP=11) | H1 (TP=9) | H2 (TP=11)
* **`coding_test`**: B6 (TP=4) | E1 (TP=0) | H1 (TP=2) | H2 (TP=0)

## 5. Error Analysis and Hypothesis Testing

Both hybridization hypotheses failed entirely, exposing a fundamental flaw in the E1 logic rather than just its proposal mechanism.

* **Why H1 Failed (Recall Destruction)**: 
  Applying E1's filters to the B6-triggered candidates completely destroyed B6's recall gains. In `MATH-SESSION`, B6 found 18 GT frames; filtering them through E1 dropped this to 9. The issue is not that E1 looks at too many frames—the issue is that E1's *acceptance criteria* (requiring large global information gain) actively rejects valid intermediate human steps.
* **Why H2 Failed (Zero Rescues)**: 
  The error analysis log showed that H2 rescued exactly **0** GT frames across the entire dataset. Why? Because the rescue criterion asked: *"Does this B6-triggered frame have high `raw_info_gain` relative to E1's selections?"* But the reason E1 missed these frames in the first place is *because* their `raw_info_gain` was low! In Math and Coding, humans select keyframes for localized, semantic changes (a fixed bug, a cleared board, a changed sign) which often correspond to *tiny* changes in global token coverage.

## 6. Conclusion and Recommendation

**Recommendation**: **NO-GO on Hybridization.**

Do not implement H1 or H2. We have proven that the core premise of E1—that a keyframe must introduce a mathematically large volume of *globally new* tokens or spatial cells—is fundamentally misaligned with domains involving destructive editing (Coding) or incremental derivation (Math). 

**Next Steps**:
Instead of trying to merge a global-coverage selector (E1) with a local-change trigger (B6), we should recognize that these domains require entirely different paradigms. 
1. **Domain Routing**: Keep E1 untouched for slide presentations where it works beautifully. 
2. **New Paradigm for Math/Coding**: Develop a specialized selector for messy domains that relies purely on local state-change detection (e.g., semantic diffs, board erasures) without enforcing a global information-gain quota.
