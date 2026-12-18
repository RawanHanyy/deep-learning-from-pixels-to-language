# Evaluation and Benchmarking
## Deep Learning from Pixels to Language

**Prepared by:** Basmala Hany Mohamed  
**Project:** Deep Learning from Pixels to Language  
**Evaluation scope:** Image Captioning and Image Colorization  
**Date:** December 2026

---

## 1. Overview

This report documents the evaluation and benchmarking results available for the image captioning and image colorization tasks.

The evaluation covers:
- Captioning performance on the official CUB test split and the shared validation split.
- Caption quality, attribute prediction, and output diversity.
- Colorization comparison across four model versions (V1–V4).
- Comparison of colorization models against local baselines and an external reference.
- Evaluation methodology, limitations, and reproducibility considerations.

The captioning and colorization results are reported on their respective evaluation splits. Results from different tasks and splits should not be interpreted as a direct comparison.

## 2. Image Captioning Evaluation

### 2.1 Evaluation Protocol

The captioning evaluation uses the CUB dataset and the saved predictions produced by the ResNet50-based captioning system.

The official test evaluation contains 5,794 images and 57,911 caption examples. A separate validation evaluation contains 800 images.

The saved evaluation uses the same images, reference captions, tokenizer, and metric implementation for the compared rows within each split.

The selected captioning checkpoint is documented as:
- Run: `caption_baseline_resnet50_2`
- Selected epoch: 6
- Validation token loss at selection: 1.86288
- Test token loss: 1.85594

### 2.2 Official Test Results

The following results are from the saved test evaluation on 5,794 images.

| Metric | Score |
|---|---:|
| BLEU-1 | 0.88048 |
| BLEU-2 | 0.73770 |
| BLEU-3 | 0.60279 |
| BLEU-4 | 0.48171 |
| ROUGE-L | 0.61694 |
| CIDEr-D | 0.39008 |
| CIDEr-D 95% confidence interval | [0.37966, 0.39982] |

These metrics measure different aspects of overlap between generated captions and reference descriptions. BLEU measures n-gram precision, ROUGE-L measures sequence overlap using the longest common subsequence, and CIDEr-D measures consensus with reference captions using TF-IDF weighting.

The results indicate substantial lexical and sequence-level overlap with the reference descriptions. However, these scores alone do not establish that captions are visually complete, diverse, or factually correct.

### 2.3 Validation Results

The separate validation evaluation contains 800 images.

| Metric | Score |
|---|---:|
| BLEU-1 | 0.88335 |
| BLEU-2 | 0.74131 |
| BLEU-3 | 0.60594 |
| BLEU-4 | 0.48348 |
| ROUGE-L | 0.61789 |
| CIDEr-D | 0.39527 |
| CIDEr-D 95% confidence interval | [0.36918, 0.42416] |

The validation scores are close to the official test scores. The two splits are reported separately and are not pooled.

### 2.4 Attribute Evaluation and Diversity

The following diagnostics were measured on the official test predictions.

| Diagnostic | Score |
|---|---:|
| Color precision | 0.97140 |
| Color recall | 0.45658 |
| Attribute-pair precision | 0.52732 |
| Attribute-pair recall | 0.23988 |
| Attribute-pair F1 | 0.32975 |
| Unique caption fraction | 0.08561 |
| Most common caption share | 0.14187 |
| Predicted vocabulary size | 74 |
| Reference vocabulary size | 3,960 |
| Vocabulary coverage | 0.01869 |
| Mean predicted caption length | 13.63 |
| Mean reference caption length | 15.26 |
| Repeated bigram fraction | 0.31274 |
| Empty caption fraction | 0 |
| Unknown-token fraction | 0 |

Color precision is high, while color recall is considerably lower. This suggests that the model is conservative when mentioning colors: the colors it predicts are often supported by the references, but it misses many reference color descriptions.

The attribute-pair scores also indicate that relationships between attributes are harder to capture than individual attributes.

The diversity diagnostics reveal a substantial limitation. Only 8.56% of generated captions are unique, and the predicted vocabulary contains 74 distinct words compared with 3,960 words in the references. The repeated bigram fraction is approximately 31.27%.

These observations suggest that the model tends to generate repetitive descriptions with limited vocabulary. Therefore, the relatively strong BLEU and ROUGE-L scores should be interpreted alongside the diversity and attribute diagnostics.

### 2.5 Human Reference Context

The saved evaluation includes a human-reference row calculated using one human caption against the remaining references.

This row is useful as a reference for the behavior of human descriptions under the same metric implementation. It is not a directly rankable model baseline because its reference configuration differs from the model prediction setting.

No tuned captioning model comparison is claimed in this report because a verified tuned-run result was not available in the inspected evaluation artifacts.

## 3. Image Colorization Evaluation

### 3.1 Evaluation Protocol

The colorization benchmark evaluates four ResNet50-based model versions (V1–V4) on the same 800-image validation split.

All systems receive identical grayscale inputs. The benchmark also includes:
- Replicated grayscale baseline.
- Mean-color baseline.
- Color-by-lightness baseline.
- Zhang et al. ECCV 2016 external colorization reference.

The benchmark uses the shared validation split and includes padded image regions in the reported metrics. Therefore, the scores describe the complete padded images.

The selected V4 checkpoint was locked at epoch 12. Its documented SHA-256 digest is:

`8004025297adbc89379098470b055d070e73422182ff6a94da74c0bd68fe2200`

### 3.2 RGB Fidelity and Structural Results

| System | RGB MAE ↓ | RGB MSE ↓ | Pooled PSNR ↑ (dB) | Mean image PSNR ↑ (dB) | SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| V1 | 0.036515 | 0.004318 | 23.6476 | 25.2871 | 0.93019 |
| V2 | 0.036391 | 0.004364 | 23.6012 | 25.3734 | 0.92984 |
| V3 | 0.037750 | 0.004484 | 23.4834 | 25.1143 | 0.92374 |
| V4 | 0.034211 | 0.004085 | 23.8877 | 25.8725 | 0.94589 |
| Replicated gray | 0.042784 | 0.006533 | 21.8492 | 24.5770 | 0.94223 |
| Mean ab | 0.045544 | 0.006075 | 22.1645 | 24.3765 | 0.94162 |
| ab by lightness | 0.042492 | 0.005926 | 22.2726 | 24.6232 | 0.93748 |
| Zhang ECCV16 | 0.065745 | 0.009329 | 20.3017 | 20.9281 | 0.91384 |

Lower MAE and MSE indicate smaller pixel reconstruction errors. Higher PSNR and SSIM indicate better reconstruction fidelity and structural similarity.

V4 achieved the lowest RGB MAE and MSE and the highest pooled PSNR, mean image PSNR, and SSIM among the evaluated systems.

### 3.3 Chroma and Color Diagnostics

| System | ab RMSE ↓ | Delta E76 ↓ | Colorfulness gap ↓ |
|---|---:|---:|---:|
| V1 | 14.1274 | 10.5292 | 14.5876 |
| V2 | 14.1056 | 10.4776 | 16.0585 |
| V3 | 14.3370 | 10.7914 | 16.4908 |
| V4 | 14.0839 | 10.3666 | 14.8958 |
| Replicated gray | 17.5224 | 13.1780 | 34.5613 |
| Mean ab | 17.0279 | 14.3580 | 30.1095 |
| ab by lightness | 16.6541 | 13.2165 | 23.9749 |
| Zhang ECCV16 | 22.3118 | 19.4786 | 18.7075 |

V4 achieved the lowest ab RMSE and Delta E76 among the four controlled project versions. V1 achieved the smallest colorfulness gap among those four versions, while V2 achieved the lowest hue error.

A lower colorfulness gap indicates that the predicted color strength is closer to the reference. Colorfulness alone does not measure color correctness.

### 3.4 Comparison Against Local Baselines

V4 reduced RGB MAE by 20.04% relative to replicated grayscale.

Its mean ab RMSE was lower than:
- Replicated grayscale by 3.438.
- Mean-color baseline by 2.944.
- Color-by-lightness baseline by 2.570.

The paired comparison against replicated grayscale showed a 95% confidence interval of 2.965 to 3.860 for the ab RMSE improvement. V4 achieved lower per-image ab RMSE on 70.8% of images.

These results support V4 as the strongest of the four controlled project versions on the reported validation benchmark.

### 3.5 External Reference Comparison

The external reference is Zhang, Isola, and Efros, *Colorful Image Colorization* (ECCV 2016), using the authors' released implementation and pretrained weights.

On this validation benchmark, V4 achieved:
- 0.03153349 lower RGB MAE.
- 3.5860 dB higher pooled PSNR.
- Lower MSE, ab RMSE, Delta E76, and colorfulness gap.
- Higher mean image PSNR and SSIM.

This comparison is descriptive rather than a controlled equal-training-data comparison. The external model uses different training data and internal preprocessing, including a 256-pixel network input. The comparison does not establish general superiority or human preference.

### 3.6 Visual Error Analysis

The saved colorization galleries include examples of:
- Low chroma error.
- Large chroma error.
- Washed-out colors.
- Incorrect background hue.

The documented examples show that V4 can preserve some bird and background structures effectively, but it may miss vivid plumage colors or assign an incorrect background hue.

These examples illustrate possible failure modes. They are selected examples and should not be interpreted as estimates of how frequently each failure occurs.

## 4. Reproducibility and Verification

The project contains a Phase 2 evaluation toolkit with metric implementations, benchmark drivers, reporting utilities, and tests.

The following test groups were executed in the local Python environment:

- Missing-artifact and driver tests: 10 passed.
- Captioning, colorization, and Phase 2 benchmark tests: 19 passed, 2 skipped.

The skipped tests require optional external metric libraries. The successful tests verify the tested metric and driver behavior; they do not demonstrate a fresh end-to-end inference run for every trained model.

The colorization integration record documents the benchmark execution, model identities, validation split, checkpoint digests, and consistency checks against Stage 4 results.

The local working copy inspected for this report did not contain the trained model checkpoints under its `outputs` directory. Consequently, this report consolidates saved evaluation artifacts and documented benchmark evidence rather than claiming that every model was retrained or reevaluated during this report preparation.

## 5. Limitations

1. Captioning diversity is limited, as reflected by the low unique-caption fraction, small predicted vocabulary, and repeated bigrams.
2. Captioning color recall and attribute-pair recall remain lower than their corresponding precision values.
3. A verified tuned captioning run was not available for a direct baseline-versus-tuned comparison.
4. Colorization results are from the validation split, not the official test split.
5. The external colorization comparison uses different training data and internal preprocessing.
6. Pixel-level metrics cannot fully represent perceptual quality or human preference.
7. The visual galleries contain selected examples and do not establish population-level failure rates.
8. Fresh local inference requires access to the corresponding model checkpoints and supporting artifacts.

## 6. Conclusion

The saved captioning evaluation demonstrates strong lexical overlap with reference descriptions on the official test set, but also reveals substantial limitations in vocabulary coverage, caption diversity, and attribute recall.

For colorization, V4 achieved the strongest overall reconstruction results among the four evaluated project versions and outperformed the included local baselines on the reported validation benchmark.

The combined findings show why evaluation should use multiple complementary metrics. Text similarity metrics should be accompanied by diversity and attribute diagnostics, while colorization should be assessed using RGB reconstruction, structural similarity, chroma error, color diagnostics, and visual examples.

The results documented here provide an evidence-based evaluation of the available captioning and colorization artifacts, while keeping validation results, official test results, and external-reference comparisons clearly distinguished.

## 7. Contribution

Basmala Hany Mohamed: Evaluation and benchmarking, including metric implementation, captioning and colorization evaluation utilities, benchmark comparisons, diagnostic analysis, and report preparation.

