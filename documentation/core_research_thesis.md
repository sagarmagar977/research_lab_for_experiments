# Core Research Thesis: Mitigating Information Loss in Educational Videos

**Thesis Title:** *Mitigating Information Loss in Educational Videos Through Hierarchical Content-Aware Frame Selection*  
**Reference Role:** Central narrative anchor for all chapters, experiments, metrics, and Google Docs thesis writing (`documentation/documentation_style.md`).

---

## 1. The Core Problem: Two-Sided Information Loss
In educational videos (slides, mathematics derivations, and live coding), compressing or summarizing a lecture fails in **two opposite directions** when selection is naive or single-stage:

1. **Losing Important Content (False Negatives / Under-Selection):**  
   Naive fixed-rate sampling or aggressive frame reduction drops completed derivation steps, erased/overwritten equations, final code outputs, or settled slide states — omitting essential knowledge the learner needed.
2. **Keeping Noisy or Incomplete Content (False Positives / Over-Selection):**  
   Retaining every intermediate writing stroke, half-typed line of code, transient highlight, hand/marker occlusion, or near-duplicate frame produces visual clutter and redundancy instead of clean, settled educational content.

---

## 2. Core Research Objective
Design, train, and evaluate a **3-level hierarchical content-aware frame selection pipeline (`L1 → L2 → L3`)** that minimizes misclassification in both directions — **neither missing true keyframes nor retaining non-keyframes** — across **Slides**, **Math**, and **Coding** lecture videos, while preserving cumulative educational information even when earlier content is later erased, scrolled, or overwritten.

---

## 3. Formal Definitions & Why "Content-Aware" Matters

- **State Frame (`L2`):** A readable, settled, potentially useful educational visual state. It may contain only partial or intermediate information (e.g., an intermediate derivation step or partially completed code block).
- **Final Keyframe (`L3`):** A State frame (`Final Keyframes ⊆ State Frames ⊆ L1 Candidates`) that preserves the educational information accumulated across its relevant preceding State frames. Crucially, a Final keyframe is **not** merely the last frame or the frame most visually similar to preceding frames—it must preserve distinct educational content, including earlier solution methods or derivations that are later erased, scrolled, or overwritten.
- **Why "Content-Aware":** Generic keyframe pickers react to raw pixel or motion differences and cannot distinguish a mid-stroke/half-typed frame from a completed step. By combining structural, directional, quality, and containment features with supervised ensemble (`ExtraTrees`, `XGBoost`, `LightGBM`, etc.) and sequence (`GRU`, `BiGRU`, `LSTM`, `BiLSTM`) models across `Slides`, `Math`, and `Coding`, the pipeline targets meaningful educational milestones rather than raw pixel motion.

---

## 4. Cascading Error Propagation & Recall-Weighted Stage Design

Because the hierarchy is strictly nested (`L3 ⊆ L2 ⊆ L1`), **false negatives compound downstream**:
- Any true keyframe dropped at **L1** or **L2** causes **irreversible information loss**—**L3** can never recover a frame it never receives (**cascading error propagation**).
- Therefore, **L1** and **L2** must prioritize **high recall** (recall-weighted optimization such as `F2-score` and recall-constrained threshold tuning) over raw accuracy or strict precision, while still maintaining sufficient precision so noisy/incomplete frames do not overwhelm **L3**.
- **L3** then balances **Precision and Recall (`F1` / `F2` / `PR-AUC`)** on the clean **L2** state stream to eliminate redundancy while preserving cumulative knowledge.

---

## 5. How the `L1 → L2 → L3` Architecture Solves Both Failure Modes

| Stage | Input → Output | Target Failure Mode Addressed | Core Responsibility |
| :--- | :--- | :--- | :--- |
| **Level 1 (L1)** | `original_frames/` → `v3_candidate_frames/` | **Redundancy (Over-Selection)** | Filters raw consecutive near-duplicates while preserving every genuine visual transition (high recall so no true state is lost early). |
| **Level 2 (L2)** | `v3_candidate_frames/` → `level2/state_keyframe/` | **Noisy / Incomplete Frames (Over-Selection)** | Separates clean, settled, readable educational visual states from transient, half-written, or motion-occluded frames. |
| **Level 3 (L3)** | `level2/state_keyframe/` → `level2/final_keyframe/` | **Cumulative Information Loss + Redundancy** | Selects non-redundant final keyframes from L2 states while **cumulatively preserving** distinct solution methods, derivation stages, and content that is later erased or replaced. |

**Architectural Design Principles (Active System):**
- **Crop-free & Grouping-independent:** Operates directly on chronological full-frame representations (`L1 → L2 → L3`) without brittle OCR bounding-box cropping or heuristic temporal clustering.
- **Content-aware lightweight features:** OpenCV/CPU-compatible visual, directional, quality, and containment features paired with classical ensemble (`ExtraTrees`, `XGBoost`, `LightGBM`, `RandomForest`, `DecisionTree`, `LogisticRegression`) and sequential neural (`GRU`, `BiGRU`, `LSTM`, `BiLSTM`) models.

---

## 6. Supervised Learning + Human-in-the-Loop (HITL) Error-Mitigation Architecture

While recall-weighted optimization (`Section 4`) reduces cascading false negatives at inference time, a hierarchical pipeline can still accumulate domain drift or systematic misclassifications on unseen lecture styles. To counter **cascading error propagation** across the system lifecycle, the methodology pairs **supervised learning** with a **Human-in-the-Loop (HITL) feedback architecture** inside the custom Streamlit Research Lab:

1. **Initial Supervised Training:** Train baseline models on manually curated sessions (`L1`, `L2`, `L3`).
2. **Model-Assisted Inference on New Video Sessions:** Run trained models on newly extracted frames (`L1 Inference`, and subsequently `L2`/`L3`) to generate draft predictions.
3. **Interactive HITL Error Correction:** A human reviewer inspects the draft predictions directly in the Streamlit Research Lab (`Candidate Frame Selector`, `Level 2 State Selector`, `Level 3 Final Selector`, `Slideshow` player with `Arrow` / `S` shortcuts, and `Session Fully Reviewed` gate), recovering dropped keyframes (false negatives before they become irreversible) and pruning noisy/duplicate predictions (false positives).
4. **Dataset Regeneration & Retraining:** Corrected sessions are exported back into the structured training pool (`Dataset Combiner`) to retrain and strengthen downstream models against hard edge cases.
5. **Evaluation Leakage Guardrail:** Held-out test folds in `StratifiedGroupKFold` remain strictly untouched by HITL corrections during evaluation so reported metrics reflect true unseen generalization.

---

## 7. Mapping Experiments & Evaluation to This Core Objective
Every chapter, experiment, and metric in the thesis must directly measure how well the system mitigates both directions of information loss:
- **Mitigating Content Loss (False Negatives):** Recall, F2-score (recall-weighted where missing a keyframe is costlier than an extra frame), missed-keyframe rate, and **end-to-end `L1 → L2 → L3` recall/error propagation**.
- **Mitigating Noise & Redundancy (False Positives):** Precision, Specificity, F1-score, PR-AUC, ROC-AUC, and **frame-reduction / compression ratio** (`Raw → L1 → L2 → L3`).
- **Generalization Without Leakage:** Session-level `StratifiedGroupKFold` (grouped by `session_id`, stratified by `domain`: `Slides`, `Math`, `Coding`) + domain-specific vs. combined evaluation + truncated-clip stress tests.

