# Audit Request: Cropping Module's Role in the Thesis Architecture

I am reconsidering whether the cropping module should remain part of my main thesis architecture.

Initially, I thought cropping would be useful for detecting and extracting text regions. However, my research direction is now focused on selecting meaningful representative frames from complete educational video frames, without grouping. I want to determine whether cropping introduces unnecessary preprocessing, information loss, or bias.

## Important: AUDIT ONLY — DO NOT MODIFY CODE

Inspect the entire repository and answer the following questions.

### 1. Locate and understand the cropping module
- Identify every cropping-related module, function, class, configuration, and dependency.
- Explain exactly what each cropping component does.
- Identify whether it uses OCR detection, bounding boxes, dilation, margins, or other region-selection techniques.

### 2. Trace its actual position in the pipeline
Trace the complete data flow:

Original frames → Level 1 → Level 2 candidate frames → Manual curator → Future Level 2 model → Level 3.

Determine:
- Where cropping is currently applied.
- Whether Level 1 receives full frames or cropped images.
- Whether cropped images replace original frames or are stored separately.
- Whether Level 2 features or annotations depend on cropped images.
- Whether any existing models were trained using cropped images.
- Whether the new ungrouped curator uses original or cropped images.
- Whether removing cropping would break any existing functionality.

Do not assume the intended architecture matches the actual implementation. Verify through code references.

### 3. Evaluate its research implications

Assess whether cropping should be:

A. Removed entirely from the main architecture.

B. Retained only as an optional preprocessing/diagnostic experiment.

C. Moved to Level 3 as a region-extraction operation, after representative keyframe selection.

D. Retained in a separate experimental branch for comparison.

Evaluate each option based on:
- Information loss and preservation of visual context.
- OCR-related bias.
- Educational slides, coding demonstrations, mathematical content, handwriting, diagrams, and motion graphics.
- Computational overhead.
- Reproducibility and experimental validity.

### 4. Check dependencies and historical experiments

Identify:
- Existing datasets and candidate-frame folders containing cropped images.
- Models trained on cropped versus original frames.
- Cached features and annotations that depend on cropping.
- Any direct imports or runtime dependencies on cropping.
- Whether cropping is used by Level 1, Level 2, Level 3, or only experimental tools.

Do not delete or overwrite any historical experiment or dataset.

### 5. Recommend a clean architecture

My current intended direction is:

Original complete frames
→ Level 1 redundancy removal
→ chronological candidate frames
→ manual annotations (Background / State / Final)
→ future grouping-independent Level 2 model
→ selected representative keyframes
→ Level 3 region detection and content extraction.

Cropping should not be mandatory before Level 2 unless there is strong evidence that it is necessary.

Explain where cropping provides genuine research value, if anywhere.

## Required report

Provide:

1. Cropping module inventory.
2. Actual dependency and data-flow map.
3. Every place where cropping affects the current pipeline.
4. Risks of removing it.
5. Comparison of the four architectural options.
6. Your recommended architecture.
7. Exact files and functions that would need modification in a future removal task.
8. A clear distinction between removing cropping from the MAIN pipeline and preserving it for historical experiments or optional Level 3 use.

**Do not implement anything. Do not modify files. Do not delete cropping modules. Do not retrain models. This task is strictly a repository audit and research recommendation.**