# Stage 4 · ResNet50 colorization training and validation

16 December 2026 · Rawan Hany Shaker Hussien · Series `r50-20261216-01`

**Selected model — V4 at epoch 12.** Its mean RGB absolute error on 800 validation images was **0.03421145**, with **23.8877 dB pooled PSNR**. It reduced MAE by 20.04% relative to repeating grayscale. It still underestimates strong colors and sometimes assigns the wrong hue to an entire background.

[Selected checkpoint](../outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt) · [Decision record](../outputs/colorization/resnet50/comparison/r50-20261216-01/validation_model_selection.json) · [Report section](rawan_resnet50_colorization_report_section.md) · [Team handoff](rawan_resnet50_team_handoff.md)

## Discussion guide

Open the saved notebooks in a notebook viewer with output display enabled. **No kernel or cell execution is needed to present these results.** All plots and examples are embedded PNGs. Tables have embedded HTML and plain text. The linked checkpoints and CSVs are local files for reproducibility. These files are unnecessary for viewing the saved outputs.

1. Start with [09 · comparison](../notebooks/colorization/resnet50/09_rawan_colorization_v1_v2_v3_v4_comparison.ipynb). Show the ranking, paired intervals and the four fixed gallery panels. Columns are grayscale, target, V1, V2, V3 and V4.
2. Open [07 · V4 training](../notebooks/colorization/resnet50/07_rawan_colorization_v4.ipynb) to explain why the selected epoch differs from the last epoch. The decoder predicts chroma and uses lightness from the input.
3. Use [08 · V4 audit](../notebooks/colorization/resnet50/08_rawan_colorization_v4_quality_audit.ipynb) to explain the gray reference, channel range and four largest errors. Images 2041 and 453 show why good pixel scores do not guarantee the correct bird color.

## 1. Controlled experiments

The dedicated runners used the existing project `.venv` with Python 3.12.10, torch 2.14.1+cu126, torchvision 0.29.1+cu126, CUDA 12.6 and an NVIDIA GeForce GTX 1650 with 4 GiB. Every version started in its own process, independently loaded the same Phase 1 encoder and initialized a fresh decoder. The parent advanced only after successful verification. There were no retries or changes to the approved budget.

| Setting | Verified value |
|---|---|
| Phase 1 source | `outputs/runs/transfer_resnet50_finetune_4/encoder_best.pt` |
| Encoder SHA-256 | `09fdbb8c8159a0fc708019bf135f4cbd63415fbde5c7e9f76bf421911d526c75` |
| Companion classifier | `outputs/runs/transfer_resnet50_finetune_4/best.pt`, epoch 19 zero-based, SHA-256 `edfef8da12787b10e95d8812922107571bc4866507b44fb62f926bbea036ffb5` |
| Architecture | ResNet50 feature widths 64, 256, 512, 1024, 2048. U-Net decoder width 128 with bilinear upsampling and four skip blocks producing 128, 64, 32, 32 channels. |
| Shared dataset | Cached `Multimodal-Fatima/CUB_train`, fingerprint `a25369cc2e51165b`, 5,194 training and 800 validation images |
| Split | `outputs/splits/split_seed42_val0.15.json`, SHA-256 `c11f5c478321196c9d66a78bbf2c4cde843a7b9f6c0985dd1ad259abb95383c1` |
| Ordered indices | `4087993a518f257fecd9b0c963795b001b56d23c5d7a0cfe58ebc1e5c7b623e3`, complete coverage without overlap |
| Preprocessing | Aspect-preserving Lanczos resize and centered padding to 224×224 with RGB (127, 127, 127). Training-only horizontal flips precede conversion to grayscale. |
| Input and target | Repeat 0.299R + 0.587G + 0.114B in three channels. Normalize with mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225). Original gray and RGB targets stay in [0, 1]. |
| Schedule | Seed 42, batch 8, 15 epochs, 650 training and 100 validation batches per epoch, zero loader workers, CUDA FP32 |
| Optimizer | AdamW, decoder learning rate 0.001, weight decay 0.0001 |

| Version and configuration | Encoder and BatchNorm | Output and objective | Gradient clipping | Trainable parameters |
|---|---|---|---|---:|
| [V1](../configs/colorization_resnet50_v1.yaml) | Frozen, evaluation mode | Sigmoid RGB, L1 + 0.2 MSE | None | 4,240,515 |
| [V2](../configs/colorization_resnet50_v2.yaml) | Frozen, evaluation mode | Sigmoid RGB, V1 loss + 0.3 centered-channel L1 | None | 4,240,515 |
| [V3](../configs/colorization_resnet50_v3.yaml) | Encoder LR 0.00001, BatchNorm updates during training | Sigmoid RGB, V1 loss | Joint norm 5 | 27,748,547 |
| [V4](../configs/colorization_resnet50_v4.yaml) | Frozen, evaluation mode | Tanh ab/128, normalized ab L1 + 0.2 reconstructed RGB L1 | Decoder norm 5 | 4,240,482 |

V2 subtracts each pixel’s mean across channels from both prediction and target before measuring their centered L1 distance. V4 multiplies predicted chroma by 128 and derives L from input gray. The evaluation adapter reverses input normalization, reconstructs RGB and clamps to [0, 1]. The RGB target supplies supervision only. Raw objectives differ across methods, so the ranking uses reconstructed RGB MAE.

## 2. Training records and resource use

[Session log](../outputs/colorization/resnet50/r50-20261216-01.log) · [Per-version logs](../outputs/colorization/resnet50/sessions/r50-20261216-01/)

The serial session started at 20:48:08 and finished verification at 23:03:55 Cairo time. Total fit time was 2 h 13 min 12 s. The wall time including startup and verification was about 2 h 16 min. Free space on E was 19.51 GiB at launch and remained above 19.09 GiB at every recorded epoch. The parent error log was empty.

| Run log | Completed | Selected epoch | Final epoch MAE | Selected history MAE | Fit seconds | Fit minutes | Peak allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [V1](../outputs/colorization/resnet50/sessions/r50-20261216-01/v1.log) | 15/15 | 15 | 0.03651522 | 0.03651522 | 1696.09 | 28.27 | 701.09 / 1054 |
| [V2](../outputs/colorization/resnet50/sessions/r50-20261216-01/v2.log) | 15/15 | 15 | 0.03639142 | 0.03639142 | 1688.68 | 28.14 | 703.81 / 1052 |
| [V3](../outputs/colorization/resnet50/sessions/r50-20261216-01/v3.log) | 15/15 | 11 | 0.03875440 | 0.03774984 | 2883.59 | 48.06 | 1552.75 / 1730 |
| [V4](../outputs/colorization/resnet50/sessions/r50-20261216-01/v4.log) | 15/15 | 12 | 0.03432623 | 0.03421145 | 1723.16 | 28.72 | 703.75 / 1058 |

**First complete epoch.** Throughput divides the true split counts by the recorded train and validation seconds. The initial estimate multiplies the sum of those seconds by 15. Fit timing also includes checkpoint and metric writes. The peak columns use PyTorch allocator counters.

| Version | Train / val seconds | Train images/s | Val images/s | Allocated / reserved MiB | Projected minutes |
|---|---:|---:|---:|---:|---:|
| V1 | 95.15 / 10.57 | 54.59 | 75.71 | 701.09 / 1054 | 26.43 |
| V2 | 98.45 / 11.15 | 52.76 | 71.74 | 703.75 / 1052 | 27.40 |
| V3 | 175.86 / 12.30 | 29.54 | 65.06 | 1552.75 / 1730 | 47.04 |
| V4 | 101.58 / 11.16 | 51.13 | 71.71 | 703.75 / 1058 | 28.18 |

Training checked finite objectives, RGB errors and gradient norms. All 60 epoch records, selected states and validation predictions passed the checks. The first strictly lowest validation MAE determines the checkpoint, preserving the earliest epoch on a tie. All 318 starting encoder entries matched the selected Phase 1 classifier. Strict reload reproduced the saved model state and the minimum history row. V1, V2 and V4 had zero changed encoder parameters or buffers. V3 changed all 159 parameter tensors and 159 buffers. The restored V3 state retained those changes. Its training MAE fell from 0.03498 to 0.03241 between epochs 11 and 15 while validation MAE rose, supporting selection of epoch 11.

## 3. Exact artifacts and MLflow

| Version | Checkpoint | History | Manifest |
|---|---|---|---|
| V1 | [`outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/best.pt`](../outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/best.pt) | [`outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/history.csv`](../outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/history.csv) | [`outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/manifest.json`](../outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/manifest.json) |
| V2 | [`outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/best.pt`](../outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/best.pt) | [`outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/history.csv`](../outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/history.csv) | [`outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/manifest.json`](../outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/manifest.json) |
| V3 | [`outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/best.pt`](../outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/best.pt) | [`outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/history.csv`](../outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/history.csv) | [`outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/manifest.json`](../outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/manifest.json) |
| V4 | [`outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt`](../outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt) | [`outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/history.csv`](../outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/history.csv) | [`outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/manifest.json`](../outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/manifest.json) |

The tracking database is `outputs/colorization/resnet50/mlflow.db`. Experiment `Rawan_Colorization_ResNet50` contains four separate smoke runs and these four full runs. The unique folder IDs above also appear in the MLflow run names.

| Version | MLflow run ID | Status | Matching metric rows | Selected checkpoint SHA-256 |
|---|---|---|---:|---|
| V1 | `1a675e1e9f4d4835954f1babf1191d16` | FINISHED | 90 | `902c64b16136565d9f3f4f6b43e396d5b0262eb8fef23a062e4a7970dfa929e3` |
| V2 | `e4090f339d5844878963c0256a08e89d` | FINISHED | 150 | `8d1d76b6cf9e44dbf4a105b970ff5d96fae9a2cfc4b57f97e7e4ebc2256a2996` |
| V3 | `2d27364c2a3843db8a3cf0e50c964a9d` | FINISHED | 120 | `a13cd329d958ac129fd2c0003233e36fbdd54f53196f90986e7b602cdaf67461` |
| V4 | `7b3f308cb4824cad9da9c82480851cbf` | FINISHED | 150 | `8004025297adbc89379098470b055d070e73422182ff6a94da74c0bd68fe2200` |

Read-only SQL checks matched all 510 metric values, keys and epoch steps. Each history and manifest matched its MLflow artifact byte for byte. The logged checkpoint paths and SHA-256 tags matched the local files. Each tracked artifact directory contains only the history and manifest, avoiding a duplicate 111 MB checkpoint. The source hashes in the four manifests also matched the working files.

## 4. Independent audits and final ranking

Each audit loaded its selected checkpoint, including the fine-tuned encoder for V3 and the Lab reconstruction path for V4. Notebook 09 then evaluated each checkpoint against the same validation loader. It checked provenance, full budgets, batch size, file hashes, order and agreement on the grayscale and target statistics. It matched the independent per-image audit results at absolute tolerance 0.000002. The saved MAE rows agree exactly across the audit and comparison CSVs.

| Model | Epoch | RGB MAE ↓ | Pooled PSNR, dB ↑ | Mean image PSNR, dB | Wins vs gray / 800 | Mean channel range |
|---|---:|---:|---:|---:|---:|---:|
| **V4 · Lab** | **12** | **0.03421145** | **23.8877** | **25.8725** | **557** | 0.08035 |
| V2 · RGB with centered-channel loss | 15 | 0.03639142 | 23.6012 | 25.3734 | 495 | 0.07277 |
| V1 · frozen RGB | 15 | 0.03651522 | 23.6476 | 25.2871 | 484 | 0.08068 |
| V3 · fine-tuned RGB | 11 | 0.03774984 | 23.4834 | 25.1143 | 461 | 0.07700 |
| Repeated gray | — | 0.04278351 | 21.8492 | 24.5770 | — | 0 |

MAE and MSE are means over RGB values in [0, 1]. The gray reference repeats luminance across RGB channels. Pooled PSNR is −10 log₁₀ of the overall MSE, while mean image PSNR averages each image’s decibel score. The target mean pixelwise RGB channel range is **0.11564207**. The range measures channel separation and does not establish hue accuracy.

| Audit folder | RGB MSE | Absolute MAE gap vs selected history | Range as % of target | Four largest errors, in order |
|---|---:|---:|---:|---|
| [V1](../outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/audit_v1/) | 0.00431756 | 5.88 × 10⁻¹¹ | 69.76% | 5039, 2908, 2041, 453 |
| [V2](../outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/audit_v2/) | 0.00436394 | 1.29 × 10⁻¹⁰ | 62.93% | 5039, 2908, 2041, 453 |
| [V3](../outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/audit_v3/) | 0.00448396 | 1.75 × 10⁻¹⁰ | 66.58% | 2041, 5039, 453, 1086 |
| [V4](../outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/audit_v4/) | 0.00408536 | 7.79 × 10⁻¹⁰ | 69.48% | 5039, 2041, 2908, 453 |

All four absolute gaps are below 2 × 10⁻⁶. Small differences arise with batch and per-image reductions. Each folder contains six checked files. `validation_summary.json` and `validation_per_image.csv` cover all 800 images. `gallery_selection.json` and `diverse_validation_gallery.png` cover 12 class-spread examples, four colorful targets and four further large errors. `error_and_color_analysis.png` compares the model with gray and the predicted channel range with the target. `largest_errors.png` separately shows the four largest errors across all 800 images, including any already in the gallery.

### Paired evidence against V1

We subtracted V1’s MAE on each matching image. Negative differences favor the variant. We sampled 800 paired positions with replacement 2,000 times per contrast, using a seeded NumPy generator (42) in V2, V3, V4 order. Intervals use the 2.5th and 97.5th percentiles of the resampled means.

| Contrast | Mean MAE difference | Wins | Ties | Losses | 95% paired interval |
|---|---:|---:|---:|---:|---|
| V2 − V1 | −0.00012380 | 407 | 0 | 393 | [−0.00034004, +0.00009389] |
| V3 − V1 | +0.00123462 | 329 | 0 | 471 | [+0.00076131, +0.00173845] |
| V4 − V1 | −0.00230377 | 569 | 0 | 231 | [−0.00266500, −0.00192671] |

![Paired intervals, validation error and channel separation](../reports/figures/colorization_resnet50/validation_comparison.png)

**Decision.** V4 wins under the declared lowest-MAE rule. It also has the highest pooled PSNR. V2 narrowly beats V1 on MAE while V1 scores higher on pooled PSNR. V2’s paired interval includes zero. V3 is the slowest run and has the largest corrected validation error. The paired intervals reflect image sampling conditional on these fitted models. The same validation data selected the epochs and variant. The intervals do not account for that selection or for variation across training seeds.

### Gallery and failure cases

The [fixed gallery](../reports/figures/colorization_resnet50/same_images_v1_v2_v3_v4.png) uses IDs 15, 569, 1100, 1642, 2166, 2719, 3276, 3830, 4351, 4894, 5448, 5992, 5039, 2041, 3705 and 2616 in that order. The last four are high-color targets. The group is diagnostic and carries no extra weight in the ranking.

V4 retains lightness and edge detail on the bird and water in 15. The sky in 2616 is plausibly blue but the yellow plumage is muted. V1 recovers more yellow in 5448 and 5039. **The selected model produces visibly weak colors on some saturated targets.** Its mean channel separation reaches only 69.48% of the original. The [error and color plot](../reports/figures/colorization_resnet50/v4_error_and_color_analysis.png) and [largest errors](../reports/figures/colorization_resnet50/v4_largest_errors.png) show the limitations.

| V4 ID | MAE | Observation |
|---|---:|---|
| 5039 | 0.140553 | Bright yellow plumage and yellow-green foliage become pale beige and olive. |
| 2041 | 0.121809 | The red bird turns brown-gray and the blue sky becomes patchy. |
| 2908 | 0.111350 | The background changes from green to blue, and the orange breast is lost. |
| 453 | 0.108542 | The prediction misses both the blue head and red breast. |

The protected [comparison directory](../outputs/colorization/resnet50/comparison/r50-20261216-01/) contains 11 files. The [ranking](../outputs/colorization/resnet50/comparison/r50-20261216-01/all_versions_validation_metrics.csv), [paired rows](../outputs/colorization/resnet50/comparison/r50-20261216-01/paired_per_image.csv), [intervals](../outputs/colorization/resnet50/comparison/r50-20261216-01/paired_vs_v1.csv), [historical changes](../outputs/colorization/resnet50/comparison/r50-20261216-01/historical_vs_corrected.csv), four `vN_largest_errors.csv` tables, comparison plot, fixed gallery and selection JSON were verified. Creating the export requires a new directory.

## 5. Historical ResNet18 versus corrected ResNet50

We matched versions using the [archived metrics](../outputs/colorization/comparison_v1_v4/all_versions_validation_metrics.csv) and checked that the archived and corrected audit IDs and target channel ranges agree. Percentage change is 100 × (corrected MAE − historical MAE) / historical MAE. Every corrected average MAE decreased and every pooled PSNR increased. The two absolute columns show unsigned magnitudes computed before rounding.

| Version | Batch 18 → 50 | MAE 18 | MAE 50 | Absolute gap | MAE change | Pooled dB 18 | Pooled dB 50 | Absolute dB gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | 8 → 8 | 0.03733143 | 0.03651522 | 0.00081621 | −2.186% | 23.4634 | 23.6476 | 0.1842 |
| V2 | 8 → 8 | 0.03761271 | 0.03639142 | 0.00122130 | −3.247% | 23.3286 | 23.6012 | 0.2726 |
| V3 | 4 → 8 | 0.03791662 | 0.03774984 | 0.00016678 | −0.440% | 23.4195 | 23.4834 | 0.0638 |
| V4 | 4 → 8 | 0.03449350 | 0.03421145 | 0.00028205 | −0.818% | 23.8131 | 23.8877 | 0.0746 |

The [historical gallery](../outputs/colorization/comparison_v1_v4/same_images_v1_v2_v3_v4.png) places the original RGB at the right edge. The corrected gallery places it beside grayscale. The same IDs allow direct visual comparison.

- **V1** recovers more yellow on 5448 and improves its MAE from 0.0422 to 0.0375. In 4894 it still misses the blue feathers, with error rising from 0.0341 to 0.0432.
- **V2** removes the historical yellow patch on 3830 and reduces its error from 0.0518 to 0.0243. It also loses some real yellow on 5448. Mean predicted channel range falls from 0.07800 to 0.07277.
- **V3** produces a stronger blue sky on 2616, reducing error from 0.0863 to 0.0538. On 2041 the sky is less consistent and error rises from 0.1071 to 0.1290.
- **V4** improves sky coverage in 2616, lowering error from 0.1203 to 0.0725. On 2908 the wrong background hue raises error from 0.0902 to 0.1113. It beats gray on 557 images compared with 570 historically.

The common batch of 8 aligns all new experiments. Historical V3 and V4 used 4, yielding 1,299 optimizer steps per epoch versus 650 today. This changes gradient noise, the number of updates and, for V3, encoder BatchNorm statistics. V3 and V4 therefore cannot isolate a backbone effect. Higher classification accuracy does not guarantee improved colorization. The historical results played no role in selection.

## 6. Notebook execution and regression checks

All nine corrected notebooks under `notebooks/colorization/resnet50/` were executed in separate project kernels. The initial audit and comparison executions created fresh evidence. The final pass ran with writing switched off and reused the verified artifacts. No extra training was triggered. The notebooks default to full run IDs, with `RUN_FULL = False` and `RUN_SMOKE = False` in every training notebook. Audit and comparison creation require explicit environment switches. The earlier corrected notebook sources were preserved under the session’s `previous_notebooks/` folder.

| Version | Saved training notebook | Saved audit notebook | Report curves |
|---|---|---|---|
| V1 | [01 · baseline](../notebooks/colorization/resnet50/01_rawan_colorization.ipynb) | [02 · audit](../notebooks/colorization/resnet50/02_rawan_colorization_v1_quality_audit.ipynb) | [Curves](../reports/figures/colorization_resnet50/v1_curves.png) |
| V2 | [03 · centered loss](../notebooks/colorization/resnet50/03_rawan_colorization_v2.ipynb) | [04 · audit](../notebooks/colorization/resnet50/04_rawan_colorization_v2_quality_audit.ipynb) | [Curves](../reports/figures/colorization_resnet50/v2_curves.png) |
| V3 | [05 · fine-tuning](../notebooks/colorization/resnet50/05_rawan_colorization_v3.ipynb) | [06 · audit](../notebooks/colorization/resnet50/06_rawan_colorization_v3_quality_audit.ipynb) | [Curves](../reports/figures/colorization_resnet50/v3_curves.png) |
| V4 | [07 · Lab](../notebooks/colorization/resnet50/07_rawan_colorization_v4.ipynb) | [08 · audit](../notebooks/colorization/resnet50/08_rawan_colorization_v4_quality_audit.ipynb) | [Curves](../reports/figures/colorization_resnet50/v4_curves.png) |

**Saved-output verification.** JSON, Python syntax and nbformat 5.10.0 validation passed. Every one of the 52 code cells had a sequential execution count and nonempty saved output. There were no saved errors, stderr streams or widget dependencies. The 29 HTML tables include configuration, parameter counts, 15-row histories, audit evidence and comparison results. All 26 embedded PNGs decoded successfully. Each training notebook has a three-panel loss, RGB MAE and pooled PSNR figure and a gray/prediction/target gallery. Each audit has three embedded figures. Notebook 09 has six, including four panels covering all 16 fixed images. The displayed full IDs and checkpoint hashes were checked against the selected records. Saved V1 loss curves use the logged MAE + 0.2 MSE because V1 records those terms separately.

**Tests.** Both suites ran from the root with the project interpreter, offline data settings, fresh temporary directories and pytest’s cache provider disabled. The focused suite covered colorization, ResNet50 runners, reporting, V3/V4, transfer learning, metrics and the Phase 2 benchmark. The complete root suite targeted `tests/`.

| Suite | Stage 3 passed / skipped | Stage 4 passed / skipped | Failures | Stage 4 seconds |
|---|---:|---:|---:|---:|
| Focused | 64 / 1 | 72 / 1 | 0 | 16.63 |
| Root | 120 / 2 | 128 / 2 | 0 | 36.89 |

Eight additional tests exercise the common recipes, incompatible batch rejection, paired statistics and ordering, earliest ties, incomplete or non-finite histories and historical alignment. Optional scikit-image was unavailable in both suites. The root suite also skipped the optional pycocoevalcap check. No dependency changes were made.

## 7. Preservation and Git summary

The following aggregate SHA-256 checks matched before and after Stage 4. File aggregates hash the concatenation of the individual lowercase SHA-256 hex digests in sorted path order. The smoke SQL check hashes the same ordered snapshots from runs, metrics, latest_metrics, params and tags.

| Protected evidence | Digest |
|---|---|
| 74 historical files, including the nine ResNet18 notebooks, historical colorization runs and figures, root tracking database, experiment 4 artifacts and Stage 1 plan | `785b9a9c4de0aa9149b2405b0a0d0747a43eeeabe9c3225db207273aa7b7d13d` |
| 20 smoke files across four local and tracked runs | `effc3cd8b4ebdcc523f36689d55bc1a3bc9a26234fa240eb5f253fcef1dd4d0b` |
| Four smoke runs’ database records | `b946b5e8c85de3ebc0ff2b2a1e2a1ab668eded572bf51b6a4aafe4c057816349` |

The Phase 1 encoder retained its original digest. After the completed runs and notebook executions, the following aggregates were checked again during final documentation. These provide a reference for the current saved artifacts.

| Stage 4 evidence | Aggregate SHA-256 |
|---|---|
| 47 files comprising 12 full training files, 24 audit outputs and 11 comparison files | `1c5d82144b36ba1844302732d0824f44c20ecf3f5244357508c127779470babe` |
| Nine corrected notebooks with outputs | `384ab595fd868f78eeebc1e26b1e0e241873ab8ab140e03ced5229fe21e76c37` |
| Eight corrected figures under `reports/figures/colorization_resnet50/` | `b010472f5ecd52bcf94b58b8d87ffa5a5750f3be3f9fbc316b6f932f8ae3178b` |

Branch `rawan/resnet50-colorization-correction` remains at `2bf30b4b8040aceabf9cc1f9e7a2649491717dd4`. The tracked diff still consists of the earlier changes to `src/training/colorization.py` and `src/training/colorization_v2.py` totaling 44 insertions and 9 deletions. There is no staged diff. The 38 untracked files across Stages 1–4 comprise four YAML recipes, six documents, nine notebooks, eight figures, three scripts, five source modules and three test modules. Git reports an existing access warning for `.pytest_cache/`. The working diff passes whitespace checks.

Stage 4 updated the two corrected batch defaults, timing/resource logging, comparison checks and nine corrected notebooks. It added `scripts/run_resnet50_series.py`, `src/evaluation/colorization_resnet50_report.py`, `tests/test_colorization_resnet50_report.py`, eight report figures and the three Stage 4 documents. Training and audit artifacts stay in ignored local output folders. No files were staged, committed or pushed.

## 8. Remaining integration work

The model selection and notebook demonstration are complete. Rana’s active CLI still requires RGB version dispatch and configuration compatibility. Any future optimization requires a separate study. Basmala’s benchmark needs Lab-aware V4 reconstruction and a decision on the missing root `src/evaluation/phase2_cli.py` entry point. The [handoff](rawan_resnet50_team_handoff.md) separates these changes from validation reruns that only require new paths.

No team implementation or shared report was changed. No optimization or official test access occurred. Work stops here for approval before integration or official evaluation.
