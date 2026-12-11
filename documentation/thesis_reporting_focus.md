# Thesis Reporting Focus & Anti-Clutter Guide (`thesis_reporting_focus.md`)

**Purpose:** Companion rulebook to [documentation_style.md](documentation_style.md) and [thesis_evidence.md](thesis_evidence.md). Governs which **evaluation metrics**, **features**, and **EDA visuals** appear in the main thesis chapters (Chapters 3–6) so the report stays concise, transparent, and defense-ready without metric or feature bloat.

---

## 1. Core Evaluation Metrics Policy (Main Text vs. Appendix)

Do **not** repeat 8–10 metrics in every table or paragraph. Report **only the 5 task-critical metrics** that directly measure information preservation vs. redundancy:

| Metric | Role in Thesis | Include in Main Tables? |
| :--- | :--- | :--- |
| **F2-Score** | Primary model-selection & optimization objective (weights Recall 2× over Precision to penalize missed content). | **Yes (Primary)** |
| **Recall** | Direct measure of information preservation (`1 - Recall` = information loss rate). | **Yes (Primary)** |
| **Precision** | Direct measure of over-selection / frame redundancy (prevents cherry-picking Recall alone). | **Yes (Primary)** |
| **PR-AUC** | Threshold-free ranking quality under class imbalance (`24.5%` L2, `35.6%` L3, `8.7%` E2E). | **Yes (Primary)** |
| **E2E Counts & Reduction** | `TP / FP / FN`, GT-L3 survival through L2 (`retained / 394`), and total frame reduction (`%`). | **Yes (E2E & Summary)** |
| *F1-Score* | Secondary balanced reference (only when contrasting balanced vs. recall-weighted models). | Optional / Footnote |
| *ROC-AUC, Specificity* | Inflated by large True-Negative counts (`TN = 3,491+`) on imbalanced video streams. | **Appendix only** |

**Rule:** Never hide poor Precision or high FP counts when reporting high Recall. Reporting `(F2, Recall, Precision, PR-AUC)` is compact **and** intellectually honest.

---

## 2. High-Signal Feature Reporting Policy

Do **not** describe all 47 L2 features and 35 L3 features individually in main chapters:
1. **Chapter 3 (Methodology):** Present features grouped into compact families (`M0–M3` for L2; `F0–F3` for L3) in a single summary table. Move the exhaustive per-feature dictionary to **Appendix A**.
2. **Chapters 4–5 (EDA & Results):** Discuss **only the top non-redundant contributing features** backed by target correlation (`|r|`) and model importance, plus note collinear pairs explicitly.

### Verified Top Contributing Features (Baseline Reference — Update After Final Model Lock)

- **L2 State-Frame Selection (Top Drivers of Temporal Settling):**
  1. `next_dt_sec` / `log_next_dt` *(collinear pair; `r = +0.378`, RF imp `0.050 / 0.046`)* — post-frame dwell duration.
  2. `dwell_ratio` *(RF imp `0.049`)* — stability duration relative to incoming gap.
  3. `next_d_ssim`, `next_pixel_mad`, `next_edge_change` *(`r = +0.263 / +0.181 / +0.216`)* — forward visual transition magnitude.
  4. `prev_d_ssim`, `prev_pixel_mad` *(RF imp `0.028 / 0.028`)* — incoming visual change.
  5. `mean_conf` / `min_conf` *(`r = +0.162 / +0.168`)* — OCR legibility/clarity of settled text.

- **L3 Final-Keyframe Selection (Top Drivers of Erasure & Superseding):**
  1. `next_state_ocr_loss` *(note: `next_state_ocr_preservation = 1 - loss`, `r = ±0.650` — report one, flag collinearity)* — fraction of text lost in the next state.
  2. `next_state_d_ssim` *(`r = +0.591`, RF imp `0.127`)* — visual jump to the next state.
  3. `max_fwd_ssim` & `max_fwd_ocr_containment` *(`r = -0.536 / -0.531`)* — whether current content is superseded by a later frame.
  4. `max_fwd_layout_containment` *(`r = -0.414`, RF imp `0.062`)* — spatial layout subsumption in future states.
  5. `next_state_layout_iou_dist` & `next_state_ocr_jaccard_dist` *(`r = +0.492 / +0.479`)* — immediate state-to-state layout/token shift.

*(Any feature retained from the winning experimental run — e.g., `E2` high-res ink erasure or `E4` windowed forward lookahead — replaces/augments the list above once finalized.)*

---

## 3. Mandatory EDA & Diagnostic Visuals Checklist (Run After Final Model Lock)

Generate these **5 high-signal figures** (avoid cramped 47×47 matrices):

- [ ] **Fig. EDA-1 — Dataset Funnel & Domain Imbalance:** Stacked/grouped bar chart of `Raw → L1 → L2 → L3` counts and positive rates across `Slides`, `Math`, and `Coding`.
- [ ] **Fig. EDA-2 — Feature-to-Target Correlation (L2 & L3):** Horizontal diverging bar chart of signed correlation (`r`) for the **top 12** features per level (shows positive vs. negative directional drivers at a glance).
- [ ] **Fig. EDA-3 — Top-Feature Correlation Heatmap (L2 & L3):** Compact `12×12` Pearson/Spearman correlation heatmap of the top contributing features per level to visibly demonstrate feature grouping and collinearity (e.g., `next_state_ocr_loss` vs. `next_state_ocr_preservation`; `next_dt_sec` vs. `log_next_dt`).
- [ ] **Fig. EDA-4 — Model Feature-Importance Ranking / Stability Heatmap:** Top 10 features ranked by fold-averaged importance (with across-fold std error bars or fold-by-feature heatmap) for both L2 and L3.
- [ ] **Fig. EDA-5 — End-to-End Cascading Error Breakdown:** Funnel / grouped bar comparing `Oracle L3` vs. `End-to-End L1 → L2 → L3` (`TP / FP / FN` and GT-L3 survival) across `Slides`, `Math`, and `Coding`.

---

## 4. Anti-Clutter Writing Checklist (Apply to Chapters 3–6)
- One core table per section (max `5–6` metric columns: `F2`, `Recall`, `Precision`, `PR-AUC`, and `TP/FP/FN` where relevant).
- Discuss **why** the top 5–7 features work (and where they fail on Math/Coding) instead of listing all 47/35 feature names in prose.
- Put full model-zoo tables, full 47/35 feature definitions, and ROC-AUC/Specificity columns in **Appendices**.
- Every claim must map directly to a persisted CSV/JSON artifact or generated EDA figure.

