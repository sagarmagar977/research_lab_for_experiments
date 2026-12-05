# Task: Completely Remove Cropping from the Active Thesis Workflow

## Objective

I have decided that cropping is no longer part of my thesis architecture.

I do not want `v3_crops/` or `v4_crops/` directories in my active session workflow.

I do not want:
- Cropping fallbacks.
- Cropping-related preprocessing.
- Cropping tabs in the main application.
- Cropping engine initialization.
- Cropping dependencies in Level 1 or Level 2.
- Cropping-related session folders being generated.
- Hidden references that cause the application to depend on cropped images.

Remove cropping functionality from the active application and main research workflow while preserving all unrelated functionality.

**This is an implementation task, not an audit-only task.**

## 1. Target architecture

The final main workflow must be:

Original Complete Frames
→ Level 1 Full-Frame Redundancy Removal
→ Full-Frame L1 Candidate Images
→ Ungrouped Manual Level 2 Curator
→ Future Grouping-Independent Level 2 Model
→ Selected Representative Keyframes
→ Future Level 3 Content Extraction

There must be no cropping stage or cropping dependency in this workflow.

## 2. Remove cropping from the active application

Inspect and remove active application integration for:

- `Single Frame Cropper`
- `Batch Crop Manager`
- Cropping-related tabs and navigation.
- Cropping settings and session controls.
- Cropping engine initialization.
- Cropping-related imports that are no longer needed by active workflows.
- Any UI options that allow users to select cropped images as the main input.

Remove unnecessary startup initialization of RapidOCR detection engines if those engines are only used by the cropping functionality.

Do not remove OCR functionality that is independently needed by other research components.

## 3. Remove cropping from Level 1

Inspect `modules/l1_inference.py` and all related modules.

- Make full-frame image input the only supported input in the active Level 1 workflow.
- Remove the batch-crop-session input mode.
- Remove code that creates, copies into, or reads `v3_crops/` and `v4_crops/`.
- Ensure original complete frames remain available.
- Preserve existing Level 1 models, inference logic, candidate selection behavior, and output functionality.

Do not unintentionally change Level 1's redundancy-removal algorithm.

## 4. Remove cropping from Level 2

Inspect every Level 2 image loader and image-resolution function.

Especially:

- `modules/l2/ungrouped_loader.py`
- `modules/l2/quality_cache.py`
- `modules/l2/l2_ungrouped_curator.py`
- Any shared candidate-image resolution utilities.

Requirements:

- Remove every `v3_crops` and `v4_crops` fallback.
- Remove any cropped-image fallback from the active workflow.
- Accept only valid full-frame candidate directories.
- If no full-frame candidate directory exists, show a clear error.
- Never silently substitute another image source.
- Preserve the new ungrouped Level 2 workflow.
- Do not reintroduce grouping dependencies.

## 5. Remove obsolete cropping dependencies elsewhere

Search the entire repository for:

- `v3_crops`
- `v4_crops`
- `run_detection_pipeline`
- `load_detection_engines`
- `single_cropper`
- `batch_manager`
- `candidate_selector`
- `batch_dataset_generator`
- Other crop-related functions, settings, imports, and directory creation logic.

For each occurrence, determine whether it is:

1. Active application functionality.
2. Historical experiment or dataset support.
3. An unrelated component that only happens to use similar terminology.

Remove active cropping dependencies and obsolete integrations.

Do not blindly delete every file containing the word crop.

If a historical tool depends on cropped datasets, preserve it separately and make clear that it is no longer part of the active application. It must not be imported or executed by the main workflow.

## 6. Session folder cleanup

For newly created sessions:

- Do not create `v3_crops/`.
- Do not create `v4_crops/`.
- Do not create other crop-specific folders.
- Preserve `original_frames/`.
- Preserve the appropriate Level 1 candidate-frame directories.
- Preserve Level 2 annotation and metadata directories.

Do not automatically delete existing crop folders or historical datasets without explicit confirmation.

The objective is to stop generating and depending on them, not destroy historical data.

## 7. Historical research preservation

Preserve existing files and data wherever they contain historical research value.

Do not delete:

- Historical datasets.
- Previous model checkpoints.
- Training notebooks.
- Existing annotations.
- Historical reports.
- Previous experimental results.

If old cropping tools must remain for reproducibility, isolate them from the active application.

## 8. Regression tests

Verify:

1. A new session does not create crop directories.
2. Level 1 accepts complete original frames.
3. Level 1 still performs its existing redundancy-removal behavior.
4. Level 1 produces full-frame candidate images.
5. Ungrouped Level 2 loads only full-frame candidates.
6. Level 2 has no cropped-image fallback.
7. Missing candidate directories produce a clear error.
8. The main application starts without initializing cropping engines.
9. The main application no longer exposes cropping tabs.
10. Existing annotations and Level 2 curation still work.
11. Legacy historical research files remain preserved.
12. No active workflow imports or depends on cropping modules.

Also inspect the actual image dimensions and visual contents to confirm that the new candidate images are complete frames rather than cropped regions.

## 9. Final report

Provide:

- All files modified.
- All active cropping functionality removed.
- All remaining historical cropping references and why they remain.
- Confirmation that new sessions do not create crop folders.
- Confirmation that Level 1 and ungrouped Level 2 still work.
- Test results.
- Any remaining risks.

Do not implement Level 3.
Do not redesign Level 2 feature extraction.
Do not train models.
Do not modify the Level 2 annotation schema.
Do not modify the frozen legacy grouped experiments.

**Final requirement: The active thesis application must operate without cropping anywhere in its main workflow, while preserving the existing research functionality that does not depend on cropping.**