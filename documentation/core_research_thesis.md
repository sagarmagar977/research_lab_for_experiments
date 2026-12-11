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

## 3. How the `L1 → L2 → L3` Architecture Solves Both Failure Modes

| Stage | Input → Output | Target Failure Mode Addressed | Core Responsibility |
| :--- | :--- | :--- | :--- |
| **Level 1 (L1)** | `original_frames/` → `v3_candidate_frames/` | **Redundancy (Over-Selection)** | Filters raw consecutive near-duplicates while preserving every genuine visual transition (high recall so no true state is lost early). |
| **Level 2 (L2)** | `v3_candidate_frames/` → `level2/state_keyframe/` | **Noisy / Incomplete Frames (Over-Selection)** | Separates clean, settled, readable educational visual states from transient, half-written, or motion-occluded frames. |
| **Level 3 (L3)** | `level2/state_keyframe/` → `level2/final_keyframe/` | **Cumulative Information Loss + Redundancy** | Selects non-redundant final keyframes from L2 states while **cumulatively preserving** distinct solution methods, derivation stages, and content that is later erased or replaced. |

**Architectural Design Principles (Active System):**
- **Crop-free & Grouping-independent:** Operates directly on chronological full-frame representations (`L1 → L2 → L3`) without brittle OCR bounding-box cropping or heuristic temporal clustering.
- **Content-aware lightweight features:** OpenCV/CPU-compatible visual, directional, quality, and containment features paired with classical ensemble (`ExtraTrees`, `XGBoost`, `LightGBM`, `RandomForest`, `DecisionTree`, `LogisticRegression`) and sequential neural (`GRU`, `BiGRU`, `LSTM`, `BiLSTM`) models.

---

## 4. Mapping Experiments & Evaluation to This Core Objective
Every chapter, experiment, and metric in the thesis must directly measure how well the system mitigates both directions of information loss:
- **Mitigating Content Loss (False Negatives):** Recall, F2-score (recall-weighted where missing a keyframe is costlier than an extra frame), missed-keyframe rate, and **end-to-end `L1 → L2 → L3` recall/error propagation**.
- **Mitigating Noise & Redundancy (False Positives):** Precision, Specificity, F1-score, PR-AUC, ROC-AUC, and **frame-reduction / compression ratio** (`Raw → L1 → L2 → L3`).
- **Generalization Without Leakage:** Session-level `StratifiedGroupKFold` (grouped by `session_id`, stratified by `domain`: `Slides`, `Math`, `Coding`) + domain-specific vs. combined evaluation + truncated-clip stress tests.
