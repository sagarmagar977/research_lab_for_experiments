# TASK: Migrate Level 2 to a Grouping-Independent Architecture

## 1. Objective

Redesign the MAIN thesis workflow so Level 2 performs supervised keyframe selection directly from chronologically ordered Level 1 candidate frames, without using any grouping algorithm.

The previous grouping-based architecture must remain in the repository exclusively for historical research, reproducibility and comparative evaluation.

This is an architectural migration, not a destructive deletion.

The new ungrouped architecture becomes the only active Level 2 workflow.

## 2. Final Architecture

Implement the following main pipeline:

Level 1: Existing trained unique/redundant frame selector
        |
        v
Level 2: Ungrouped chronological candidate frames
        |
        v
Manual Keyframe Curator
        |
        v
Human annotations: Background / State / Final
        |
        v
Future lightweight feature extraction
        |
        v
Supervised Level 2 keyframe selection
        |
        v
Selected independent keyframes
        |
        v
Level 3: Visual content and region extraction

IMPORTANT:

- No L2.1 grouping.
- No group-based partitioning.
- No group-dependent sequence boundaries.
- No requirement for grouping_runs.json.
- No dependency on group IDs for the new pipeline.

## 3. Preserve the Previous Architecture

Do NOT delete or overwrite:

- modules/l2/grouping_engine.py
- Existing grouping approaches A1, A2, B2.
- Existing grouping UI.
- Existing KeyframeSelectorL2_2.
- Existing grouped supervised experiments.
- Existing training notebooks.
- Historical evaluation reports.
- Existing caches and ground-truth annotations.

Preserve these components as a legacy research/benchmark implementation.

The new main workflow must never invoke them.

Clearly separate legacy and new implementations in the UI and code organization.

Do not silently fall back to grouping if the new workflow encounters an error.

## 4. Inspect the Existing Application First

Before modifying code, inspect:

- app.py
- modules/l2/
- modules/l2_manual_keyframe_curator.py
- modules/l2_keyframe_lab.py
- modules/l2_grouping_lab.py
- modules/l2_supervised_pilot_lab.py
- Existing session-directory resolution.
- Existing Level 1 candidate-frame directories.
- Existing annotation and cache formats.

Trace every dependency between grouping and the current Level 2 workflow.

Produce a dependency report before implementation.

## 5. Implement Ungrouped Candidate-Frame Access

The new Level 2 workflow must:

1. Read Level 1 candidate frames directly.
2. Support the existing candidate-frame directory structures.
3. Resolve the correct candidate directory using existing repository conventions.
4. Sort frames chronologically using timestamps or verified filename ordering.
5. Display all candidate frames without grouping.
6. Preserve frame filenames, timestamps and session identity.
7. Handle missing frames and malformed metadata safely.

Do not combine multiple sessions into one sequence.

Every session must maintain its own chronological ordering.

## 6. Adapt the Manual Keyframe Curator

The existing manual curator is important for building our new supervised dataset.

Modify it to support two clearly separated modes:

- Legacy grouped annotation mode, preserved for historical work.
- New ungrouped annotation mode, used for all future curation.

The new mode must not read grouping_runs.json.

It must display all Level 1 candidate frames chronologically.

Preserve the existing annotation capabilities:

- Final keyframe.
- Intermediate State keyframe.
- Background / non-keyframe.

Preserve keyboard shortcuts where possible:

- F = Final.
- S = State.
- U = Unmark / Background.

Keep navigation, zoom, image preview, lightbox and automatic saving functional.

Add clear session and domain identification.

## 7. Annotation Dataset Structure

Preserve existing compatible annotation fields and introduce the necessary metadata without breaking historical records.

The new annotation dataset should support:

- session_id
- frame_id
- frame_filename
- timestamp_sec
- chronological_idx
- domain_type
- is_keyframe
- role_type
- annotation_source
- annotated_at
- feature_version (when features become available)

For the new workflow, group_id must not be required.

Use a null/absent group identifier rather than introducing artificial grouping.

Supported domains should include:

1. Slides.
2. Slides with annotations.
3. Coding demonstrations.
4. Mathematics and handwritten mathematics.
5. Handwritten notes.
6. Motion graphics and animated instructional content.

Keep the annotation schema extensible.

CRITICAL LABELING RULE:

Do not automatically label unannotated frames as Background.

Only consider a session fully annotated when the curator explicitly marks it as completely reviewed.

Partially annotated sessions must remain distinguishable from fully curated sessions.

## 8. Protect Future Feature Engineering

We are deliberately postponing the new feature extractor and model training until manual curation is completed.

However, design the architecture to support future chronological feature extraction.

Future Level 2 features will include:

OCR:
- ocr_loss
- ocr_preservation
- prev_tokens_added
- prev_tokens_removed
- num_tokens
- unique_tokens
- has_ocr
- spatial_coverage_frac
- spatial_cells_count
- d_layout_iou

Visual:
- d_ssim
- log_laplacian_var
- image-quality features
- edge-density and edge-difference features.

Temporal:
- prev_dt_sec
- next_dt_sec
- dwell_ratio_next_vs_prev
- chronological position.

Do not implement group-relative features.

Do not introduce ViT or CNN dependencies into the new main Level 2 workflow.

Do not delete historical feature caches.

Feature extraction will be addressed in a separate implementation phase.

## 9. Future Model Compatibility

The new architecture must support future training and inference using:

- XGBoost.
- GRU / BiGRU.
- LSTM / BiLSTM.
- TCN.
- Other lightweight temporal models.

The future sequence models must operate on chronological session-level sequences.

They must not require L2.1 group boundaries.

Do not implement or retrain these models in this task.

## 10. UI Changes

Make the new ungrouped Level 2 workflow the default main workflow.

The UI should clearly distinguish:

- Main Level 2: Ungrouped Keyframe Selection.
- Legacy Research: Grouping-Based Experiments.

The old research tools should remain accessible for comparison, but must not be required to run the new workflow.

Avoid confusing users with old grouping controls in the new workflow.

## 11. Mandatory Safety and Compatibility Requirements

- Level 1 must remain completely unchanged.
- Do not modify the Level 1 trained models.
- Do not modify the existing Level 2 grouped research implementation.
- Do not delete historical annotations.
- Do not overwrite historical experiment results.
- Do not break existing session directories.
- Do not rename existing caches unnecessarily.
- Do not introduce artificial groups.
- Do not introduce silent grouping fallbacks.
- Do not start model training.
- Do not start feature-extractor redesign.

Use isolated new modules where appropriate.

Preserve backward compatibility for existing sessions.

## 12. Testing and Verification

After implementation, verify:

1. The application launches successfully.
2. Level 1 works exactly as before.
3. The new Level 2 loads L1 candidate frames without grouping.
4. Frames are displayed in chronological order.
5. The curator supports all three annotation classes.
6. Annotations persist after refreshing the application.
7. Partially curated sessions are not treated as fully labeled.
8. The new workflow runs when grouping_runs.json is absent.
9. The new workflow never calls GroupingEngine.
10. The legacy grouping interface still works.
11. Existing historical annotations and reports remain accessible.
12. Multiple sessions remain independent.

Include automated tests for the critical dependencies wherever possible.

## 13. Execution Phases

PHASE 1: Repository and dependency audit.

PHASE 2: Design the new ungrouped architecture.

PHASE 3: Implement direct Level 1 candidate-frame access.

PHASE 4: Adapt the manual curator.

PHASE 5: Integrate the new Level 2 workflow into the application.

PHASE 6: Verify legacy research preservation and new workflow independence.

PHASE 7: Produce an implementation and testing report.

Do not proceed to feature extraction or model training.

## 14. Final Report Requirements

Report:

- Files created.
- Files modified.
- Files deliberately preserved.
- Old grouping dependencies removed from the main workflow.
- New execution flow.
- Manual curator changes.
- Annotation schema changes.
- Tests performed and their results.
- Remaining limitations.

Most importantly, demonstrate that the new main thesis pipeline works independently of grouping while the old grouped implementation remains available for research comparison.

Do not claim success unless the new workflow has actually been tested.