# Task: Train Six Visual and Hybrid Deep Learning Architectures for L2 Keyframe Selection

## Objective

Extend the existing L2 supervised learning-capacity pilot by training six architectures using transfer learning and our annotated educational-video frame dataset.

The six architectures are:

1. CNN
2. ViT
3. ViT + GRU
4. ViT + LSTM
5. CNN + GRU
6. CNN + LSTM

The purpose is to determine whether pretrained visual encoders improve temporal keyframe selection when combined with GRU or LSTM.

## 1. Audit existing implementation first

Inspect the existing supervised pilot:

- Dataset and ground-truth annotations.
- Actual frame image paths.
- Existing pretrained ViT weights and CNN implementations, if available.
- Existing GRU and LSTM implementations.
- Existing LOSO evaluation scripts.
- Existing model artifact structure.
- Existing UI model-selection mechanism.

Identify reusable code and pretrained weights.

Do not duplicate large pretrained models unnecessarily.

Write a short audit report before implementation.

## 2. Dataset

Use the same annotated dataset as the existing supervised pilot:

- 7 annotated sessions.
- 1,264 frames.
- 126 positive keyframes.
- 70 Final.
- 56 State.
- 1,138 Background.

Preserve the original three-class annotations.

Use the existing leave-one-session-out (LOSO) evaluation.

Do not randomly split neighboring frames between training and testing.

For temporal architectures, construct chronological sequences within the existing L2.1 groups. Preserve group boundaries and session boundaries.

Prevent all held-out-session leakage.

## 3. Architecture A: Standalone CNN

Use a pretrained ResNet-18 or an already available compatible pretrained CNN.

Train two variants:

- Frozen backbone + newly initialized three-class classification head.
- Partially fine-tuned backbone + classification head.

Input: individual frame images.

Output: Background, State, Final probabilities.

Use actual images and labels, not only engineered feature CSVs.

## 4. Architecture B: Standalone ViT

Use the existing compatible pretrained ViT-B/16 weights where possible.

Train two variants:

- Frozen ViT backbone + newly initialized classification head.
- Partially fine-tuned final transformer blocks + classification head.

Input: individual frame images.

Output: Background, State, Final probabilities.

Use actual frame images and annotations.

Do not confuse cached ViT embeddings with a trained ViT classifier.

## 5. Architecture C: ViT + GRU

Architecture:

Chronological frame sequence
→ pretrained ViT encoder applied to each frame
→ sequence of visual feature vectors
→ GRU
→ three-class classification head.

Start with a frozen ViT backbone and train the GRU and classification head.

Then test partial ViT fine-tuning as a separate experiment.

## 6. Architecture D: ViT + LSTM

Architecture:

Chronological frame sequence
→ pretrained ViT encoder
→ sequence of visual feature vectors
→ LSTM
→ three-class classification head.

Start with a frozen ViT backbone.

Then test partial ViT fine-tuning separately.

## 7. Architecture E: CNN + GRU

Architecture:

Chronological frame sequence
→ pretrained CNN encoder applied to each frame
→ sequence of visual feature vectors
→ GRU
→ three-class classification head.

Start with a frozen CNN backbone.

Then test partial CNN fine-tuning separately.

## 8. Architecture F: CNN + LSTM

Architecture:

Chronological frame sequence
→ pretrained CNN encoder
→ sequence of visual feature vectors
→ LSTM
→ three-class classification head.

Start with a frozen CNN backbone.

Then test partial CNN fine-tuning separately.

## 9. Training requirements

For all six architectures:

- Use pretrained CNN/ViT weights.
- Replace original classification heads where appropriate.
- Use the same dataset and class mapping.
- Use appropriate class imbalance handling.
- Use conservative augmentation.
- Apply dropout and weight decay where appropriate.
- Monitor training and validation loss.
- Use early stopping with session-level validation drawn only from training sessions.
- Record training time, parameter count and inference time.

Do not train the CNN or ViT from scratch.

Use efficient batch sizes compatible with the available GPU memory.

## 10. Evaluation

Use identical LOSO folds for all six architectures.

Report:

- Training and validation accuracy.
- Training and validation loss.
- Precision, recall and F1.
- Macro F1.
- Per-class F1.
- Confusion matrices.
- Per-session performance.
- Pooled LOSO performance.
- Final-class performance.
- State-class performance.
- Background false-positive rate.

Also evaluate the existing selection budgets:

- K = 126.
- K = 254.

Follow the existing evaluation methodology exactly. Clearly document how K is applied.

Compare all six architectures against the existing XGBoost, GRU and LSTM baselines.

Do not compare training accuracy with LOSO test performance.

## 11. Required comparisons

Answer these research questions:

1. Does CNN outperform ViT as a standalone visual classifier?
2. Does ViT + GRU outperform standalone GRU?
3. Does ViT + LSTM outperform standalone LSTM?
4. Does CNN + GRU outperform standalone GRU?
5. Does CNN + LSTM outperform standalone LSTM?
6. Does GRU consistently outperform LSTM when using the same visual encoder?
7. Does partial fine-tuning improve unseen-session performance compared with frozen feature extraction?
8. Which model handles State and Final labels better?
9. Which model generalizes best to unseen coding and mathematics sessions?

## 12. Artifact organization

Save all new models inside the existing supervised pilot directory.

Use separate directories:

models/
    cnn/
    vit/
    vit_gru/
    vit_lstm/
    cnn_gru/
    cnn_lstm/

Save weights, architecture configurations, preprocessing parameters, class mappings, inference implementations and evaluation metadata.

Do not overwrite existing XGBoost, GRU or LSTM artifacts.

## 13. UI integration

After training and inference validation, add the six architectures to the existing model-selection UI.

Keep the existing options:

- XGBoost
- GRU
- LSTM

Add:

- CNN
- ViT
- ViT + GRU
- ViT + LSTM
- CNN + GRU
- CNN + LSTM

The final UI should allow selection between all nine models.

Use the correct input type for each architecture:

- XGBoost: engineered features.
- GRU/LSTM: existing temporal feature sequences.
- CNN/ViT: individual frame images.
- Hybrid models: chronological frame-image sequences.

Do not retrain models when the user switches the selection.

Do not expose a model as available unless its training, artifact saving and inference have succeeded.

## 14. Final report

Create:

l2_visual_temporal_architecture_comparison.md

Include:

- Initial audit.
- Six architecture descriptions.
- Pretrained model details.
- Training configurations.
- LOSO methodology.
- Training curves.
- Performance tables.
- Per-session and per-class results.
- K=126 and K=254 results.
- Fine-tuning comparisons.
- Overfitting analysis.
- Computational cost.
- UI integration status.
- Recommended next experiments.

## Strict constraints

- Do not modify frozen L2.2 A–E2/F methods.
- Do not modify ground-truth annotations.
- Do not overwrite existing models.
- Do not introduce random frame-level splitting.
- Do not leak held-out-session information.
- Do not change existing baseline implementations.
- Keep all experiments isolated and reproducible.

First audit the existing implementation, then implement and validate each architecture incrementally. Report any failed experiment explicitly.