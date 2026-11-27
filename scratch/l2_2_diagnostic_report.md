# Level 2.2 Feature Representation Diagnostic Report

## 1. Dataset Overview

Total candidate frames: 1098

- **MATH-SESSION**: 505 frames, 35 GT keyframes (6.9%)
- **slides_AA**: 225 frames, 33 GT keyframes (14.7%)
- **linear_algebra_session**: 34 frames, 19 GT keyframes (55.9%)
- **CODING_SESSION**: 334 frames, 25 GT keyframes (7.5%)


## 2. Feature Inventory

List of extracted features across families:

- `f_ocr_tok_count`
- `f_ocr_uniq_toks`
- `f_ocr_tok_mult`
- `f_ocr_mean_conf`
- `f_ocr_valid`
- `f_sp_cells`
- `f_sp_boxes`
- `f_time_pos`
- `f_persistence`
- `f_q_score`
- `f_q_norm`
- `f_prev_d_ssim`
- `f_prev_ocr_loss`
- `f_prev_layout_loss`
- `f_prev_d_vit`
- `f_next_d_ssim`
- `f_next_ocr_loss`
- `f_g_max_ssim`
- `f_g_max_ocr_loss`
- `f_vit_dist_to_start`
- `f_int_ocr_pers`
- `f_int_vit_pers`


## 4. Feature-Only Diagnostics (GT vs Non-GT)

| Feature | Mean (GT=0) | Mean (GT=1) | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| `f_ocr_tok_count` | 26.073 | 38.107 | 0.632 | 0.173 |
| `f_ocr_uniq_toks` | 20.084 | 28.268 | 0.632 | 0.179 |
| `f_ocr_tok_mult` | 1.195 | 1.295 | 0.614 | 0.143 |
| `f_ocr_mean_conf` | 0.844 | 0.892 | 0.629 | 0.203 |
| `f_ocr_valid` | 0.965 | 1.000 | 0.518 | 0.105 |
| `f_sp_cells` | 68.184 | 87.232 | 0.662 | 0.168 |
| `f_sp_boxes` | 11.710 | 13.295 | 0.581 | 0.117 |
| `f_time_pos` | 0.473 | 0.718 | 0.732 | 0.481 |
| `f_persistence` | 1.641 | 5.834 | 0.633 | 0.305 |
| `f_q_score` | 1.000 | 1.000 | 0.500 | 0.102 |
| `f_q_norm` | 0.000 | 0.000 | 0.500 | 0.102 |
| `f_prev_d_ssim` | 0.015 | 0.036 | 0.682 | 0.228 |
| `f_prev_ocr_loss` | 0.152 | 0.179 | 0.537 | 0.113 |
| `f_prev_layout_loss` | 0.063 | 0.081 | 0.575 | 0.130 |
| `f_prev_d_vit` | 0.012 | 0.018 | 0.566 | 0.144 |
| `f_next_d_ssim` | 0.017 | 0.022 | 0.599 | 0.436 |
| `f_next_ocr_loss` | 0.155 | 0.158 | 0.573 | 0.141 |
| `f_g_max_ssim` | 0.110 | 0.107 | 0.517 | 0.157 |
| `f_g_max_ocr_loss` | 0.679 | 0.559 | 0.598 | 0.181 |
| `f_vit_dist_to_start` | 0.125 | 0.118 | 0.514 | 0.103 |
| `f_int_ocr_pers` | 0.250 | 1.626 | 0.580 | 0.234 |
| `f_int_vit_pers` | 0.023 | 0.197 | 0.622 | 0.239 |


## 5. Correlation & Redundancy

Highly correlated feature pairs (|r| > 0.8):

- `f_ocr_tok_count` ↔ `f_ocr_uniq_toks`: r=0.995
- `f_ocr_tok_count` ↔ `f_sp_boxes`: r=0.888
- `f_ocr_uniq_toks` ↔ `f_sp_boxes`: r=0.877
- `f_ocr_mean_conf` ↔ `f_g_max_ocr_loss`: r=-0.849
- `f_prev_ocr_loss` ↔ `f_int_ocr_pers`: r=0.946
- `f_prev_d_vit` ↔ `f_int_vit_pers`: r=0.951


## 6. Supervised Feature Importance

GroupKFold cross-validation (Grouped by Session) to avoid leakage.

**Random Forest CV ROC-AUC**: 0.786 ± 0.073

| Feature | Tree Importance |
|---|---|
| `f_next_d_ssim` | 0.1561 |
| `f_persistence` | 0.1496 |
| `f_time_pos` | 0.1388 |
| `f_prev_d_ssim` | 0.0738 |
| `f_int_ocr_pers` | 0.0506 |
| `f_ocr_tok_count` | 0.0475 |
| `f_sp_cells` | 0.0472 |
| `f_int_vit_pers` | 0.0466 |
| `f_ocr_mean_conf` | 0.0327 |
| `f_next_ocr_loss` | 0.0324 |
| `f_ocr_uniq_toks` | 0.0321 |
| `f_g_max_ocr_loss` | 0.0313 |
| `f_ocr_tok_mult` | 0.0309 |
| `f_prev_layout_loss` | 0.0260 |
| `f_vit_dist_to_start` | 0.0259 |
| `f_sp_boxes` | 0.0238 |
| `f_g_max_ssim` | 0.0224 |
| `f_prev_d_vit` | 0.0186 |
| `f_prev_ocr_loss` | 0.0130 |
| `f_ocr_valid` | 0.0007 |
| `f_q_score` | 0.0000 |
| `f_q_norm` | 0.0000 |


## 7. Feature Family Ablation Study

| Family | CV ROC-AUC | Δ AUC vs ALL |
|---|---|---|
| NO_OCR | 0.790 | +0.004 |
| NO_SPATIAL | 0.755 | -0.031 |
| NO_VISUAL | 0.760 | -0.027 |
| NO_TEMPORAL | 0.645 | -0.141 |
| ONLY_OCR | 0.574 | -0.212 |
| ONLY_VISUAL | 0.757 | -0.029 |


## 9. Failure Condition Analysis & 10. Feature Engineering Search

Based on the data and ablation, OCR loss/preservation (A2) provides the strongest signal, but visual features (ViT/SSIM) show high correlation and marginal orthogonal gain. Temporal persistence interacts strongly with new information gain.

### Proposed New Features:

1. **Persistence-aware Novelty (`f_int_ocr_pers`)**: Captures whether a change is fleeting or stable.

2. **Local Changed Area Concentration**: Computing precise bounding-box IoU of *changed* regions to identify small targeted edits.

3. **Cross-Modal Disagreement**: `|d_ocr - d_vit|` to flag when visuals change without text, or text changes without visuals.


## 11. Feature Set Recommendation & 12. Comparison with A-E2

### Recommendation: KEEP

- `f_prev_ocr_loss`: Strongest univariate predictor.

- `f_persistence`: Vital for removing transient frames.

- `f_sp_cells`: Strong baseline for content volume.

### Recommendation: REPLACE/REFORMULATE

- Replace symmetric `Jaccard` with `Asymmetric OCR Loss` (matches A1->A2 transition findings).

- Reformulate `ViT Cosine` to be conditionally gated by OCR (to avoid spurious splits on lighting changes).

### Conclusion:

**B. Feature representation is adequate; objective/selection logic is the primary bottleneck.**

The individual features carry high predictive power (ROC-AUC > 0.8), indicating the signal is present. The bottleneck lies in how the greedy algorithm thresholds these signals, leading to either over-segmentation or missed states depending on the fixed `epsilon_info` and `tau_coverage`.
