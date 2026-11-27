# Level 2.2 — Exploratory Analysis of Human-Curated Keyframes

## Objective

Conduct a systematic exploratory data analysis (EDA) of our manually curated GT keyframes to discover visual, textual, spatial, temporal, and structural patterns associated with human keyframe selection.

The objective is to discover evidence-backed candidate features from the curated dataset, rather than starting with predetermined feature formulas and trying to justify them afterward.

This is a research-only task. Do not implement or modify the production selector.

## 1. Audit the annotation dataset

* Locate all GT annotation files and map each annotation to its source frame, timestamp, session, and L2.1 group.
* Reconcile discrepancies in previously reported GT counts and session names.
* Verify that selected and unselected candidates are correctly identified.
* Report dataset sizes and annotation coverage per session and group.
* Preserve the existing annotations exactly; do not relabel GT frames.

## 2. Analyze GT keyframes independently

Extract and analyze available properties of GT frames, including:

* OCR token count, token composition, confidence, reading order, and line/region structure.
* Spatial distribution of text and content: occupancy, density, position, alignment, and layout.
* Visual structure using existing ViT embeddings, SSIM-related data, and other cached visual features.
* Readability, clipping, occlusion, and OCR failure indicators where measurable.
* Content characteristics that can be derived reliably from existing data, such as equations, code-like structures, headings, or repeated text patterns.

Identify recurring patterns, variability, outliers, and differences between sessions.

Do not assume that a property is important merely because it appears frequently in GT frames.

## 3. Analyze the surrounding video context

For each GT keyframe, inspect the available preceding and following candidates, and other candidates in its L2.1 group.

Investigate:

* What new content appears relative to preceding frames?
* What content disappears, is replaced, or moves?
* Does the selected frame preserve information absent from later frames?
* Does it show a new intermediate state, a correction, an addition, a derivation, a code change, or a different visual arrangement?
* Are similar properties present in unselected frames?
* Are there cases where the selected frame is less dense or less visually stable than nearby unselected frames?

Do not assume the selected frame must be the last, most complete, most stable, or densest frame.

Use the existing frame order and timestamps. If a comparison is impossible because required frames or metadata are missing, record the limitation rather than inventing an explanation.

## 4. Perform matched GT-versus-non-GT analysis

Compare each GT frame with non-GT candidates from the same L2.1 group whenever possible.

Analyze both individual features and combinations of properties. Investigate differences in content, layout, spatial changes, temporal evolution, and unique contribution within the group.

Use suitable descriptive statistics, visualizations, effect sizes, and discrimination metrics where appropriate. Define every metric precisely and report uncertainty when feasible.

Avoid treating correlated frames as independent evidence. Report per-session results and investigate whether findings are driven by a single video or domain.

## 5. Discover candidate feature families

Based on the observations, propose new measurable features only where the data supports them.

For each candidate feature, specify:

* The observed pattern motivating it.
* Its operational definition and formula.
* Whether it uses frame-level, pairwise, temporal, or group-relative information.
* Required inputs and extraction cost.
* GT-versus-non-GT evidence.
* Counterexamples and failure modes.
* Whether it can be computed at the intended selection stage without future-information leakage.

Distinguish observed associations from hypotheses about why humans selected a frame.

## 6. Required deliverables

Create `level2_2_curated_keyframe_eda.md` containing:

1. Dataset and annotation audit.
2. GT-only exploratory findings.
3. Matched GT-versus-non-GT comparisons.
4. Temporal and group-level case studies.
5. Per-session findings and counterexamples.
6. Ranked candidate feature families, with supporting evidence.
7. Unresolved questions and recommended next experiments.

Save any useful diagnostic tables and plots separately in a clearly named research-output directory.

Do not train a model, tune selection thresholds, change the selector, or begin implementing the proposed features. Reuse cached data where possible, and document any additional extraction performed.

The final report must distinguish actual measured results from interpretations and speculative explanations.
