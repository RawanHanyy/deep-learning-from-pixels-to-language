# ResNet50 colorization migration plan

> Historical development record. Earlier pending decisions and commands describe this stage only. See [full training and V4 selection](rawan_resnet50_stage4_full_results.md), [completed integration](rawan_resnet50_stage5_integration_results.md) and [archived recipes, scripts and notebooks](https://github.com/RawanHanyy/deep-learning-from-pixels-to-language/tree/archive/rawan-resnet18-colorization). Reproduction commands outside the verified examples remain unverified in the current tree.

Stage 1 audit • 16 December 2026 • From Pixels to Language

**Decision for Rawan.** The trained Phase 1 ResNet50 is available and won validation top-1 accuracy with 623/800 correct. Its exported encoder matches the selected classifier exactly. Both existing decoder builders accepted it on CUDA. The four saved colorization experiments remain valid historical ResNet18 comparisons. No corrected colorization scores exist yet.

**Before training.** Protect existing outputs, verify the encoder and split at every entry point, and measure training memory on the 4 GB GPU. The current CLI only dispatches V4. The benchmark's RGB loader fails on V4. These affect team integration independently of the backbone change. Implementation and training await approval.

## 1. Synchronization and scope

- Repository root is `E:\GitHub Projects\deep-learning-from-pixels-to-language`. Paths below are relative to it unless absolute. Both fetch and push URLs for `origin` are `https://github.com/RawanHanyy/deep-learning-from-pixels-to-language.git`.
- Started on clean `main` at `03fbad38ffbe16186ed9b6d0fe3e1c5085cd6885`. No tracked, staged or ordinary untracked work. Sandbox Git reported an inaccessible pytest cache. The normal-user status check before the merge was clean. A per-command trust setting handled the sandbox ownership mismatch without changing global Git settings.
- `git fetch origin` confirmed 0 outgoing and 9 incoming commits. No incoming addition collided with a local file. `git merge --ff-only origin/main` advanced main by 37 files, 4,331 insertions and 6 deletions. `git switch -c rawan/resnet50-colorization-correction` created the current local branch.
- **Synchronized HEAD, main and origin/main** all equal `2bf30b4b8040aceabf9cc1f9e7a2649491717dd4`, 0 ahead and 0 behind. No push or local commit.
- Preserve ignored `outputs/runs/`, `outputs/colorization/`, `outputs/resnet50_debug.log`, `mlruns/`, `mlflow.db`, `.venv/` and caches. The shared split and four report PNGs are tracked. A clone alone cannot reproduce the trained weights. The ignore file also contains the malformed pattern `mlflow.db-*mlflow.db`. Check database sidecars before staging anything.
- Evidence includes the README, configs, source, tests, project and transfer reports, notebook sources and saved outputs, local run files, read-only SQLite queries, MLflow artifacts and Git history. The scratch and captioning branches of the pipeline share components. Keep their APIs and encoder choices stable. No official test images or saved test predictions were opened. Historical test numbers below come only from existing summaries and documentation.

## 2. Which transfer model won?

**Verified on validation.** `src/training/trainer.py`, `Trainer._is_better`, maximizes validation top-1 and breaks ties with lower loss. For each full run, the best row of `history.json` agrees with `best.pt` and `summary.json`. Recomputing all six validation metrics with `src/evaluation/predictions.py::summarize` on `predictions_val.npz` reproduced the summaries exactly. All index arrays matched the same ordered 800 IDs. Epochs in the table are one-based. The files store 14, 22 and 19.

| Run under `outputs/runs/` | Best / total | Correct | Top-1 | Top-5 | Cross-entropy |
|---|---:|---:|---:|---:|---:|
| `transfer_resnet18_frozen_3` | 15 / 15 | 478 | 59.750% | 86.125% | 1.606984257698059 |
| `transfer_resnet18_finetune` | 23 / 25 | 601 | 75.125% | 94.125% | 1.0652801990509033 |
| `transfer_resnet50_finetune_4` | 20 / 25 | 623 | **77.875%** | 94.000% | 1.1172376871109009 |

| Validation metric, saved fractions | R18 frozen | R18 fine-tuned | R50 fine-tuned |
|---|---:|---:|---:|
| Top-1 float32 | 0.5975000262260437 | 0.7512500286102295 | 0.7787500023841858 |
| Top-5 float32 | 0.8612499833106995 | 0.9412500262260437 | 0.9399999976158142 |
| Macro precision | 0.6242519841269841 | 0.7872499999999999 | 0.815734126984127 |
| Macro recall | 0.5975 | 0.75125 | 0.77875 |
| Macro F1 | 0.5869297091797092 | 0.7467294094794095 | 0.7757118159618159 |
| Final training accuracy | 0.7509630200308166 | 0.9971109399075501 | 0.9932614555256065 |
| Training minutes | 73.52340181271235 | 150.82508152325948 | 159.6311033129692 |

ResNet50 gained 22 correct predictions, or 2.75 percentage points, over fine-tuned ResNet18. Fine-tuned ResNet18 had the lower validation loss and slightly higher top-5. These are different training recipes with one run each. Classification performance cannot establish which colorizer will win. The four five-epoch ResNet18 search trials under `transfer18_grid_00/01` and `transfer18_random_00/01` reached 59.625%, 47.375%, 46.625% and 60.500% validation top-1 respectively.

**Archived Phase 1 test figures.** The following values are transcribed from the three `summary.json` files for reconciliation only. No new test evaluation was performed and these numbers played no part in selection.

| Saved test metric | R18 frozen | R18 fine-tuned | R50 fine-tuned |
|---|---:|---:|---:|
| Loss | 1.7472881078720093 | 1.1853746175765991 | 1.1856813430786133 |
| Top-1 | 0.5640317797660828 | 0.7183293104171753 | 0.7571625709533691 |
| Top-5 | 0.8391439318656921 | 0.9152571558952332 | 0.926130473613739 |
| Macro precision | 0.5751434034584385 | 0.7262279218413744 | 0.7737171579289952 |
| Macro recall | 0.5679197432344871 | 0.7202848883079886 | 0.758366754545915 |
| Macro F1 | 0.5652477024671794 | 0.7188979318356503 | 0.7570950084328206 |

`docs/transfer_learning_report_section.md` rounds the original test accuracies to 56.40%, 71.83% and 75.72%. `docs/transfer_evaluation_results.md` and `reports/project_report.md` use a separate CPU FP32 evaluation with 56.44%, 71.82% and 75.72%. The two ResNet18 originals used AMP. Precision and hardware are plausible explanations for the small differences. The local `outputs/transfer_evaluation/` gallery is absent, so the independent report was checked as documentation only. Keep the two series labeled separately.

## 3. Checkpoint identity and training recipe

**Verified original classifier**

`E:\GitHub Projects\deep-learning-from-pixels-to-language\outputs\runs\transfer_resnet50_finetune_4\best.pt`

**Required starting encoder for every corrected version**

`E:\GitHub Projects\deep-learning-from-pixels-to-language\outputs\runs\transfer_resnet50_finetune_4\encoder_best.pt`

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `best.pt` | 287481593 | `edfef8da12787b10e95d8812922107571bc4866507b44fb62f926bbea036ffb5` |
| `encoder_best.pt` | 94351511 | `09fdbb8c8159a0fc708019bf135f4cbd63415fbde5c7e9f76bf421911d526c75` |

1. The `cub-classification` MLflow run `430c34e2e2bd43449175dfc99ea0765d` is FINISHED. Both files in `mlruns/1/430c34e2e2bd43449175dfc99ea0765d/artifacts/` match the above hashes. `final_val_acc` is the best score. Latest epoch `val_acc` is only 0.7724999785423279. The unsuffixed ResNet50 run and `_2` are FAILED, `_3` remains marked RUNNING in SQLite. All three directories contain configuration and model summary only. The status alone cannot establish a live process. The completed frozen ResNet18 run has local artifacts but no corresponding row in this database.
2. CPU `torch.load(..., weights_only=True)` inspection found a 200-class model with trainable ResNet50, 25 history rows on disk and the selected epoch 19 in the classifier. The optimizer has 161 entries and sampled steps of 51,940, consistent with 20 × 5,194 / 2. The validation history rises from 10.75% at epoch 1. On cached validation image 15, the reloaded classifier reproduced the saved top class and logits within 0.00000477 maximum absolute difference.
3. Removing `encoder.` from classifier `model_state` keys produced exactly the export's `state_dict` keys. All **318/318** tensors and buffers were finite and matched via `torch.equal`. Each ResNet18 export likewise matched 120/120. Export metadata records `source_run=transfer_resnet50_finetune_4`, `val_acc=0.7787500023841858`, size 224 and the normalization below. The evidence supports actual CUB-trained weights. Never substitute `last.pt`, an ImageNet download, an untrained model or another run.
4. `src/training/classification.py::run_classification` reloads the validation winner with `load_classifier` and calls `src/models/checkpoint.py::save_encoder`. The original recipe has `pretrained: true` and `freeze_backbone: false`. Rebuilding disables ImageNet initialization before strict state loading, which explains the exported `pretrained: false`. `load_encoder` reconstructs from that recipe. `src/models/__init__.py` imports the registrations in `pretrained_resnet.py`, and `registry.py::build_encoder` selects by name. The optional one-channel stem sums weights. Leave the original three-channel stem intact.

**Executed settings.** Use the run's `config.yaml` and checkpoint config as evidence. The three `configs/cls_transfer_resnet*.yaml` templates specify batches 32, 32 and 16. The actual batches were 8, 8 and 2 with learning rates 0.001, 0.0001 and 0.00005. ResNet50 used CUDA FP32, seed 42, zero workers, no subset, 25 epochs, AdamW, weight decay 0.01 excluding 1-D parameters, one warmup epoch, cosine schedule to 0.01 of initial LR, smoothing 0.1, clip 5 and patience 7. The report records earlier instability with mixed precision. Global average pooling, dropout 0.3 and a 2048→200 linear head give 23,508,032 encoder and 409,800 head parameters. The ResNet18 classifiers each have 11,279,112 parameters.

The selected checkpoint's configuration equals the archived YAML, and its history equals the first 20 entries of `last.pt`. The stem optimizer moment is nonzero. At epoch 25 all 318 encoder state entries differ from the selected epoch. This also rules out accidentally using the final epoch as the export.

## 4. Data, preprocessing and decoder compatibility

- `outputs/splits/split_seed42_val0.15.json` has local SHA-256 `c11f5c478321196c9d66a78bbf2c4cde843a7b9f6c0985dd1ad259abb95383c1`. Compare the ordered index arrays as well, since line endings can change a file hash. The cached `Multimodal-Fatima/CUB_train` Arrow file contains 5,994 examples and 200 labels. Train and validation cover every index exactly once, with 5,194 and 800 examples. Validation has four per class, training has 26 for 194 classes and 25 for six. The 0.15 fraction is applied per class with rounding, yielding 13.35% overall.
- `src/training/loaders.py::make_stratified_split` regenerated both ordered arrays exactly from cached labels with seed 42. Phase 1 saved `split_file: null`, which uses `get_split` and the seed/fraction cache. All saved validation indices agree, and ResNet50 validation labels agree with the cache. The checkpoint lacks a training-index digest. Use the explicit shared file for Phase 2. The classification loader opens both official datasets even when final evaluation is disabled. Use `src/data/colorization.py::load_colorization_loaders` with `include_test=False`.
- `src/data/image_processing.py` converts to RGB, resizes proportionally with Lanczos and centers on a 224×224 canvas filled with (127,127,127). Phase 1 uses the default caption-aware training augmentation and no validation augmentation. RGB means **(0.485, 0.456, 0.406)** and standard deviations **(0.229, 0.224, 0.225)** are saved in both classifier and export.
- `CUBColorizationDataset.__getitem__` applies a 50% training-only mirror before `prepare_colorization_sample` derives gray = 0.299R + 0.587G + 0.114B. Replicate gray to three channels and normalize each with the saved RGB statistics. Keep gray and RGB target in [0,1]. Inference uses the same resize and helper. Include padding consistently. The current split checks use assertions and miss duplicates within a split, negative IDs and missing coverage. `subset=N` takes the first N train and at least one, normally N/4, validation images. Such samples are class-ordered and unsuitable for selection.
- `src/models/colorization.py::ColorizationUNet` and `src/models/colorization_lab.py::LabColorizationUNet` derive skip widths from `encoder.stage_channels`. ResNet18 uses (64,64,128,256,512). Actual ResNet50 CUDA outputs were (64,112²), (256,56²), (512,28²), (1024,14²), (2048,7²) in channels and spatial area. The four bilinear upsample/concatenate `DecodeBlock` inputs were **3072, 640, 320, 96** channels, with outputs 128, 64, 32, 32. A final interpolation restores 224². No channel rewrite is indicated. Existing ResNet18 decoder weights cannot be transplanted by changing a path.
- With the verified export, both frozen wrappers override `train` to keep the encoder in evaluation mode. A bare `load_encoder(freeze=True)` sets evaluation mode once and disables gradients, but the saved `freeze_backbone=False` means a later standalone `train()` can reactivate BatchNorm. Preserve the wrappers and test their buffers after optimization. Full colorization `model_state` includes the encoder and replaces the freshly loaded state, so strict shape checks alone cannot prove which same-architecture source was used.

## 5. Historical ResNet18 experiments

All nine notebooks use `outputs/runs/transfer_resnet18_finetune/encoder_best.pt` and the shared split. Each full run below lives under `outputs/colorization/`. Its model is `<folder>/best.pt`, its history is `<folder>/history.csv` and its audit is `<folder>/audit_vN/`. These paths refer exclusively to the historical series.

| Version | Full folder | Method | Batch | Selected epoch |
|---|---|---|---:|---:|
| V1 | `transfer18_finetune_rawan_full_v1` | Frozen, sigmoid RGB, L1 + 0.2 MSE | 8 | 11 |
| V2 | `transfer18_chroma_v2_full` | Frozen, V1 + 0.3 L1 on RGB minus per-pixel channel mean | 8 | 15 |
| V3 | `transfer18_unfrozen_v3_full` | Trainable encoder, V1 objective, encoder LR 1e-5, decoder LR 1e-3 | 4 | 13 |
| V4 | `transfer18_lab_v4_full` | Frozen, tanh ab/128, normalized ab L1 + 0.2 reconstructed RGB L1 | 4 | 14 |

All four used width 128, seed 42, 15 epochs, AdamW with decay 1e-4 and decoder LR 1e-3. V3 and V4 clip at 5. V4 takes reconstruction lightness from the gray input. Its targets supply ab only for supervision. `RGBAdapter` reverses normalization to recover gray for RGB evaluation. V2 and V4 chroma losses use different spaces and scales. Compare reconstructed RGB on the same images. Different batch sizes and clipping also limit causal claims.

| Validation audit | Mean RGB MAE ↓ | Pooled PSNR in dB ↑ | Beats gray / 800 | Beats V1 / 800 |
|---|---:|---:|---:|---:|
| V1 | 0.03733142660639714 | 23.463408727222426 | 490 | — |
| V2 | 0.03761271427385509 | 23.3285615179922 | 478 | 409 |
| V3 | 0.03791661638126243 | 23.419544947012994 | 468 | 373 |
| V4 | **0.03449349515751237** | **23.813102649636633** | 570 | 612 |

**Verification.** Each checkpoint epoch and `best_val_mae` matched its minimum history row. Recomputing mean MAE and −10 log10(mean RGB MSE) from each 800-row `validation_per_image.csv` reproduced the comparison. The ordered indices, gray MAE and target channel ranges agree exactly across versions. History and audit MAE differ by less than 2e-9, consistent with aggregation order. Each frozen model preserved 120/120 ResNet18 state entries. V3 differs on all 120, consistent with updating the encoder. Its original initialization is supported by the path, code and logs, without an independent start-of-run hash.

V4 reduced historical MAE by 7.602% versus V1. Its mean RGB channel range was 0.07000 versus target 0.11564, and just 0.0879 versus 0.5107 for fixed example 5039. This is a diagnostic proxy for muted color. It cannot measure hue correctness. The gray baseline achieved MAE 0.04278351212825328 and pooled PSNR 21.849188883651493 dB. Validation has already informed development. Generalization remains unmeasured here.

**Tracking and figures.** Read-only `mlflow.db` shows four finished `retrospective_import` runs in experiment 4, `Rawan_Colorization_V1_to_V4`. The four archived histories and four summaries in `mlruns/4/` match their local files byte for byte. `scripts/backfill_colorization_mlflow.py` logs paths rather than colorization weights and defaults to a file store unless given a URI. Preserve these imports. PNG integrity checks passed for 19 colorization outputs, eight run figures and the four tracked figures under `reports/figures/colorization/`. The labels and epochs on `04_final_model_comparison.png` agree with the histories. The per-image CSVs support the color observations above. Visual inspection of the 16-row fixed gallery shows all four versions miss the vivid red plumage on image 2041. On 3830, V2 adds a bright yellow patch absent from the target. More color alone can mislead.

## 6. Notebook findings

All files are under `notebooks/colorization/`. JSON parsing, `nbformat.validate` on parsed documents and the no-conversion notebook read, and Python syntax checks passed for all nine v4.5 files. There were no saved error outputs. No cell was executed, edited or cleared. The training logs in 01/03/05/07 match every field in all 15 full-history rows per version. The JSON outputs in 02/04/06/08 match the corresponding local summaries. These checks support historical use of each notebook. They do not prove a fresh end-to-end run in the current environment.

The path table in section 5 specifies each version's inputs and outputs. All training notebooks consume CUB training data, the R18 export and split, producing the checkpoint and history. All audit notebooks consume the corresponding full checkpoint, export and validation split, producing `validation_summary.json`, `validation_per_image.csv`, `gallery_selection.json`, `diverse_validation_gallery.png` and `error_and_color_analysis.png`. Each audit has 12 class-spread, four highly colored and four model-specific worst examples. Use the fixed comparison set for cross-model judgments. Common dependencies include PyTorch, torchvision, datasets, Pillow, NumPy, Matplotlib and the project modules. Displays use IPython. The curves and comparison use pandas.

| Notebook | Cells / code | Verified historical behavior | Required in a separate ResNet50 copy |
|---|---:|---|---|
| `01_rawan_colorization.ipynb` | 20 / 10 | V1 pair and shape checks, `build_colorization_model`, `run_colorization`, `show_colorization`, curves and validation examples from best weights. Duplicate display cells and Agg warnings. | Set verified export and fresh V1 paths. Protect the full run, which is enabled now. Release the preview model before training. |
| `02_rawan_colorization_v1_quality_audit.ipynb` | 10 / 4 | V1 epoch 11, `colorization_audit.run_validation_audit`, batch 8, seed 42. Asserts the literal R18 directory name. | Change the directory guard along with both checkpoints and `audit_v1`. Check frozen RGB identity. |
| `03_rawan_colorization_v2.ipynb` | 20 / 9 | V2 `run_colorization_v2`, weight 0.3, full training enabled, curves and examples. Optional export example is commented out. | Pin the same export, use fresh V2 paths, guard full execution and verify the chroma coefficient. Avoid the placeholder export. |
| `04_rawan_colorization_v2_quality_audit.ipynb` | 10 / 4 | V2 epoch 15, same RGB audit and plots, batch 8, seed 42. | Point to new V2 and `audit_v2`, verify loss metadata to distinguish the two frozen RGB models. |
| `05_rawan_colorization_v3.ipynb` | 14 / 6 | Runs pytest, `run_colorization_v3`, `transfer18_unfrozen_v3_smoke` with 32/8 images and full V3. `RUN_FULL=True`. Final text points to a stale 02 filename. | Isolate both paths, disable automatic full training, free smoke objects, test both LR groups and direct readers to 06. |
| `06_rawan_colorization_v3_quality_audit.ipynb` | 10 / 4 | V3 epoch 13, standard RGB audit, batch 8, seed 42. Loads fine-tuned model state. | Use new export, V3 checkpoint and `audit_v3`. Verify the initialization record and restore the updated encoder. |
| `07_rawan_colorization_v4.ipynb` | 12 / 5 | Lab round-trip check, `run_colorization_v4`, `transfer18_lab_v4_smoke` with 32/8 images and full V4. Text says disabled but `RUN_FULL=True`. | Separate smoke/full paths, default full execution off, verify two-channel ab, gray-derived lightness and finite gradients. |
| `08_rawan_colorization_v4_quality_audit.ipynb` | 8 / 3 | V4 epoch 14, `run_v4_validation_audit`, `load_lab_checkpoint` and `RGBAdapter`, batch 8, asserts 800. | Change both paths and `audit_v4`, retain RGB conversion and replace hardcoded historical reference scores with new audit inputs. |
| `09_rawan_colorization_v1_v2_v3_v4_comparison.ipynb` | 15 / 7 | Reads all four best files, audit CSVs and JSONs. Compares IDs and target proxies, performs 2,000 paired bootstrap draws with seed 42, loads four models for 16 shared examples and ranks mean RGB MAE. | Replace the entire directory map and output root. Assert split and source identities, pass checkpoint normalization explicitly, preserve the fixed IDs and recompute the ranking. |

Notebook 09 writes `outputs/colorization/comparison_v1_v4/` with `all_versions_validation_metrics.csv`, `paired_vs_v1.csv`, `validation_model_selection.json`, `fixed_gallery_selection.json` and three PNGs. Its gallery loader currently relies on matching ImageNet defaults. Scalar target statistics alone cannot prove pixel identity. Preserve the actual IDs in order for a repeatable comparison.

- Class-spread group — 15, 569, 1100, 1642, 2166, 2719, 3276, 3830, 4351, 4894, 5448, 5992.
- High target color group — 5039, 2041, 3705, 2616.

## 7. Team integration and remaining blockers

**Ownership evidence.** Rawan's `a344d96`, `18d0204` and `fb71909` cover the transfer model, training infrastructure and configs. `cdf4169`, `f09c0fb`, `ea6ef91`, `20991e4`, `73e4526`, `cae9850` and `6806cd7` establish the colorization series, comparison, tracking, figures and report. Basmala's `c9837cc` added the toolkit, merged in `3182fd6`. Rana's `1396857`, `7b41af8`, `3349d6e` and `526ef93` brought evaluation source, tests and reports into the root. All 13 corresponding root files are byte-identical to the nested toolkit copies. Rana's `2bf30b4` adds CLI integration, V4 config, shared preprocessing and inference. Avoid copying the toolkit over the root. Coordinate one authoritative implementation and retain compatibility with the historical checkpoints.

### Rana — CLI and optimization

| Area | Evidence and required action after approval |
|---|---|
| V4 inference | `src/cli.py::_colorization_predict` → `src/evaluation/colorization_inference.py::predict_colorization_image` → `src/models/colorization_lab.py::load_lab_checkpoint`. The historical CLI passed. A compatible corrected V4 should need new `--checkpoint`, `--encoder-checkpoint` and unique `--output` paths, then a regression run. Test this with real corrected weights. |
| V4 validation | Active `_colorization_evaluate` calls `src/evaluation/colorization_v4_audit.py::run_v4_validation_audit`. Explicitly supply `--split val`, split file, both paths and a fresh audit directory. The parser defaults to test, which this handler rejects. This is a validation audit only. |
| Version dispatch | `src/cli.py` defines `_colorization_train` at 52 and 119, `_colorization_evaluate` at 189 and 297 and the `TASKS` key twice. Runtime inspection confirmed train 119, predict 276, evaluate 297. The active train handler rejects every version except v4 and precludes `--set`, resume and smoke-batches. Consolidate dispatch with Rana if all four must run through the CLI. For RGB prediction/evaluation add compatible RGB routing, retaining the existing Lab branch. Direct trainer calls remain available. |
| Configuration | `configs/colorization_v4.yaml` points to absent `outputs/runs/encoder_best.pt` and treats `outputs/colorization/best.pt` as a directory, producing a nested `best.pt/best.pt`. `configs/colorization_baseline.yaml` has a placeholder encoder and lacks the active version key. Create explicit, separately named R50 configs. Do not repoint shared legacy defaults silently. |
| Optuna | `docs/rawan_colorization_setup.md` assigns tuning to Rana and the benchmark guide expects a tuned checkpoint. No colorization study, objective, optimized checkpoint or executable Optuna integration was found in the fetched history, source, configs, local outputs or MLflow records. `src/cli.py::_cls_search` and `src/training/search.py::run_search` currently serve classification grid/random search. Off-repository work is unknown. If a tuned variant is required, integrate Rana's actual objective or implement it with her, then run a fresh validation-only R50 study with independent trials, output paths and tracking. Keep it distinct from the four controlled runs. |

The recent change to `src/data/colorization.py` extracts the previous luminance and normalization math into a shared helper. Keep it. `src/evaluation/caption_inference.py`, the caption training, decoder and evaluation modules need no change for this colorization migration.

### Basmala — evaluation and benchmarking

**Reproduced blocker.** `src/evaluation/colorization_benchmark.py::load_model_checkpoint` always calls `build_colorization_model`. On the actual V4 checkpoint strict loading failed for `head.2.weight` with shape [2,32,1,1] versus [3,32,1,1] and for the bias with length 2 versus 3. This predates the migration. Having the expected metadata keys does not establish Lab compatibility. A path change alone cannot fix it.

- For V1–V3, `load_model_checkpoint` and `make_model_predictor` already produced finite RGB from the historical checkpoints. Keep strict loading. Resolve a portable, verified encoder path instead of depending on the embedded absolute Windows path. Preserve legacy path support. Check source identity, shape, normalization and split before evaluation. The loader currently retries unrestricted deserialization on any exception. Restrict loading to trusted artifacts and surface errors explicitly.
- For `experiment=v4_lab_ab` route through `load_lab_checkpoint` plus `src/evaluation/colorization_v4_audit.py::RGBAdapter` on the correct device in eval mode, or reconstruct with the input gray in the predictor. Never clamp raw ab as if it were RGB. Require finite RGB [B,H,W,3] in [0,1]. Keep `src/evaluation/colorization_metrics.py::per_image_metrics`, `summarize_metrics` and `paired_comparison` shared. The NumPy metrics and `colorization_open_baselines.py::make_zhang_predictor` have no ResNet-specific channel dependency.
- `phase2_evaluation_basmala/src/evaluation/phase2_cli.py` contains `run_colorization`, `evaluate_colorization_cli` and `build_parser`. Root `src/evaluation/phase2_cli.py` is missing, confirmed by module lookup. The guide's root module command cannot currently run. Agree on exposing that entry point or calling root `run_colorization_benchmark` directly. Preserve the existing V4 audit command. The nested `scripts/run_phase2_evaluation.ps1` defaults to test, and `.sh` explicitly requests test. Both invoke captioning and write shared report locations. Do not use them for development.
- For `run_colorization_benchmark` explicitly choose validation, the shared split, corrected model/history paths, fresh outputs and the intended reference. It otherwise defaults to test and the last model. Size and normalization checks should compare canonical values. `fit_chroma_baselines` takes up to 400 images from shuffled, augmented training data. Fix and record the sampled IDs and seed for repeatability. Manage memory because the driver loads all models simultaneously.
- `src/evaluation/phase2_report.py::colorization_section` reports the mean of per-image PSNR. Use and label `psnr_pooled` for consistency with notebook 09, or show both separately. Historical V4 illustrates the difference, 25.94955 versus 23.81310 dB. `build_report` writes its target directly. Pass a separate path. `reports/phase2_evaluation_section.md` currently contains only a heading. No local `outputs/evaluation/` benchmark was found.
- **New runs are necessary.** Regenerate validation tables, paired intervals, gray and training-fitted baselines, SSIM, Lab errors, colorfulness diagnostics, galleries and curves from corrected checkpoints. Keep failure galleries separate from the fixed comparison. After selection and lock, coordinate a single final official evaluation. Historical results cannot serve as corrected benchmarks.

## 8. Environment and baseline

| Check | Observed on this machine |
|---|---|
| Interpreter | `.venv\Scripts\python.exe`, Python 3.12.10, 64-bit Windows |
| Framework | torch 2.14.1+cu126, torchvision 0.29.1+cu126, CUDA runtime 12.6, CUDA available and a tensor operation succeeded |
| GPU | NVIDIA GeForce GTX 1650, compute capability 7.5, driver 592.82. NVIDIA reported 4,096 MiB total and 3,935 MiB free. PyTorch reported about 3,295 MiB free after CUDA initialization. Memory is time-dependent. |
| Storage | E drive 15.30 GiB free, C drive 16.64 GiB free at inspection. Recheck before multiple runs and MLflow copies. |
| Requirements | All 13 declared package constraints satisfied. `pip check` found no broken requirements. datasets 5.1.0, pandas 3.1.0, NumPy 2.5.4, Pillow 13.0.0, Matplotlib 3.11.2, tqdm 4.70.1, ipykernel 7.4.0, kagglehub 1.0.3, PyYAML 6.0.3, MLflow 3.17.2, pytest 9.2.0. The README's older torch 2.6.0/cu124 scratch setup differs from this working installation. |
| Additional packages | `nbformat` is absent in the venv. Validation used the existing `E:\My Programs\Python\Python314\python.exe` with nbformat 5.10.0. Optional pycocoevalcap, scikit-image, transformers and Optuna are absent from the venv. The optional Zhang baseline needs scikit-image and external assets. No packages were changed. |
| Data cache | `C:\Users\Rawan Hany\.cache\huggingface\datasets\Multimodal-Fatima___cub_train\default\0.0.0\bd3988995e6db193427255abdebd522afe24ce76\cub_train-train.arrow`, 590,181,976 bytes. Offline loader fingerprint `a25369cc2e51165b`. Official test availability was left unverified. |

**Tests.** Ran the root suite once successfully using the existing venv, `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, Agg and two CPU threads per library. A first attempt yielded 64 passes, two skips and 24 temporary-directory setup errors from Windows access denial. The rerun used an isolated fresh temporary path with normal-user permissions. **88 passed, 2 skipped, 0 failed, 0 errors in 28.40 s.** The skipped checks were `tests/test_caption_metrics.py:36` (pycocoevalcap) and `tests/test_colorization_metrics.py:36` (skimage). The nested toolkit's three duplicate tests were not counted twice.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:MPLBACKEND='Agg'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
.\.venv\Scripts\python.exe -B -m pytest tests -q -rs -p no:cacheprovider --tb=short --basetemp (Join-Path $env:TEMP ("rawan-stage1-" + [guid]::NewGuid().ToString("N")))
```

**Integration checks.** The real offline loader initially needed permission for the Hugging Face cache lock. It then returned finite train and validation batches with matching 3×224×224 input/target and 1×224×224 gray. ResNet50 checks used one held-out image and existing RGB and Lab builders with fresh decoder heads, no gradients or optimizer step. Both returned finite reconstructed RGB with all frozen encoder buffers unchanged, no trainable encoder parameters and total parameter counts 27,748,547 and 27,748,514 respectively. These are compatibility checks only. The root tests cover synthetic optimization, transfer, data, Grad-CAM, checkpointing, metrics and benchmarks. The synthetic decoder tests use small scratch or dummy encoders. The existing suite missed the real V4 benchmark mismatch.

The historical V4 CLI predicted a temporary PNG from validation image 15. Its pixels exactly matched direct Lab reconstruction after rounding. `RGBAdapter` differed from direct reconstruction by at most 4.18e-7 before rounding. V1–V3 benchmark smoke predictions each had shape [1,224,224,3]. V4 failed as described above. No experiment was trained or rewritten. No corrected decoder gradient, optimizer-step memory, sustained runtime or validation-quality claim is established.

## 9. Proposed implementation after approval

These are proposed paths and changes. None were implemented in Stage 1.

### Change map

| Scope | Files and intended work |
|---|---|
| Rawan's experiment setup | Add `configs/colorization_resnet50_v1.yaml`, `configs/colorization_resnet50_v2.yaml`, `configs/colorization_resnet50_v3.yaml` and `configs/colorization_resnet50_v4.yaml`. Create separate copies of the nine filenames in section 6 under `notebooks/colorization/resnet50/`. Resolve the repository by walking ancestors, since `ROOT.parent.parent` fails one level deeper. Preserve all original outputs. |
| Provenance and safety | Add a shared opt-in preflight, proposed `src/training/colorization_preflight.py`. Call it from `src/training/colorization.py::run_colorization`, `src/training/colorization_v2.py::run_colorization_v2`, `src/training/colorization_v3.py::run_colorization_v3` and `src/training/colorization_v4.py::run_colorization_v4` for the new series. Centralize duplicated seed, metadata and output checks. Retain version-specific loss and optimizer behavior, including V3 `make_optimizer` and V4 `lab_loss`. |
| Artifacts and tracking | Preserve current checkpoint keys and CSV columns. Add version, experiment, encoder name, source run and digest, portable encoder reference, split digest, seed, resolved config, environment, code revision and run ID. Record the initial encoder match before any updates. Add live logging via `src/training/tracking.py` or a dedicated colorization logger. Keep `scripts/backfill_colorization_mlflow.py::RUNS` and its historical imports separate. |
| Audits | Use `src/evaluation/colorization_audit.py::run_validation_audit` and `src/evaluation/colorization_v4_audit.py::run_v4_validation_audit` with explicit paths. Add or wrap provenance and normalization validation, keeping `evaluate_validation`, `choose_examples` and `RGBAdapter`. Avoid the V4 audit's historical default destination. Use `src/visualization/colorization.py::show_colorization` with RGB output only. |
| Reuse without architectural edits | `src/models/base.py`, `registry.py`, `pretrained_resnet.py`, `classifier.py`, `checkpoint.py`, `colorization.py` and `colorization_lab.py` already support the required layouts. Leave the shared Phase 1 export mechanism alone. Reuse `src/data/image_processing.py` and `src/data/colorization.py`. Put additional split checks in preflight or coordinate shared changes with Rana. |
| Team changes | Coordinate `src/cli.py`, separate YAML files and any RGB extension of `src/evaluation/colorization_inference.py` with Rana. Coordinate root `src/evaluation/colorization_benchmark.py`, `src/evaluation/phase2_report.py` and the missing root `src/evaluation/phase2_cli.py` with Basmala and Rana as in section 7. Do not overwrite nested or root implementations wholesale. |
| Regression coverage | Add `tests/test_colorization_resnet50.py` and `tests/test_colorization_cli.py`. Coordinate adapter coverage in `tests/test_phase2_benchmark.py`. Retain `tests/test_colorization.py`, `tests/test_colorization_v3.py`, `tests/test_colorization_v4.py`, `tests/test_colorization_metrics.py` and `tests/test_transfer_learning.py`. Add explicit V2 loss and metadata checks. Keep large local checkpoint tests separate from portable offline tests. |
| Documentation after results | Label historical versus corrected results in `README.md` and a separate R50 report next to `docs/rawan_colorization_report_section.md`. Update stale instructions in `docs/rawan_colorization_setup.md`, `docs/rawan_colorization_audit.md`, `docs/rawan_colorization_v3_setup.md` and `docs/rawan_colorization_v4_setup.md` as appropriate. Keep `reports/figures/colorization/` intact and use `reports/figures/colorization_resnet50/` for new figures. |

### Order of work and acceptance checks

1. **Freeze the inputs.** Confirm the branch, recheck the two SHA-256 values, source run, architecture, metadata, strict keys, equality with the selected classifier, and exact ordered train/validation IDs. Record dataset fingerprint and sample IDs. Fail closed on missing, stale or incompatible artifacts. Require the same export for every version and every trial. Never initialize a version from another colorizer.
2. **Separate outputs before any run.** Use `outputs/colorization/resnet50/<version>/<smoke-or-full>/<run-id>/`, with audits under each full run and `outputs/colorization/resnet50/comparison/<comparison-id>/` for the four-way report. Refuse any occupied destination. Use a distinct MLflow experiment such as `Rawan_Colorization_ResNet50` and unique names such as `R50_V1_RGB_frozen_smoke_<run-id>`. Retain `best.pt`, `history.csv` and the resolved manifest. Explicitly select the intended SQLite URI. Never import corrected runs under historical names.
3. **Test compatibility and failure cases.** Check five feature maps, output shapes, finite values and ranges, loader/CLI pixel parity, strict save/reload behavior, RGB versus Lab routing and mismatched checkpoint rejection. Include wrong encoder, wrong source with matching shape, duplicate or negative indices and occupied output paths. Regression-test historical ResNet18 loading.
4. **Run small training checks first.** Start with one or two examples per batch in FP32 and measure peak allocated and reserved VRAM through backward and AdamW's first step. Start with V3 for the highest likely memory demand. Confirm finite nonzero decoder gradients and changed decoder weights in every version. For V1/V2/V4 compare all encoder parameters and BatchNorm buffers before and after the step. For V3 verify disjoint exhaustive LR groups, finite encoder gradients and actual encoder updates. Check V4 gradients through ab and RGB conversion. Stop on non-finite values. Run a separate one-epoch 32/8 smoke per version and reload its best checkpoint. No smoke score enters selection.
5. **Lock the full comparison settings.** Retain 224, width 128, seed 42, the split, training-only flips, version-specific losses, freezing, learning rates and 15-epoch budget. Aim for a common feasible batch size, record any departure from historical batches and the effect on optimization, and agree any methodological change before the full series. Do not assume historical batch sizes fit. Release preview and smoke models. Estimate wall time and disk from measured runs before committing to four runs for the December 19 discussion.
6. **Train each full version from scratch at the decoder only.** Reload the verified encoder on each launch. Keep it frozen for V1, V2 and V4 and fine-tune it for V3. Log the whole history. Save on strictly lower validation RGB MAE, retaining the earliest epoch on a tie. Reload the selected state for analysis because trainer return values represent the final epoch. Keep optional optimization studies separate from the controlled comparison.
7. **Compare fairly.** Run all 800 validation images through each best checkpoint. Match exact IDs, targets, gray references and preprocessing. Use the declared primary rule from notebook 09 and `validation_model_selection.json`, lowest full-validation mean RGB MAE. Support it with pooled PSNR, paired counts and bootstrap intervals, gray baseline, color diagnostics and the same 16 images. Inspect the fixed gallery before sign-off. Treat worst cases as diagnostics. Obtain approval before changing the rule. Neither V4 nor any backbone is guaranteed to win.
8. **Hand off only verified results.** Supply the four new paths, histories, manifests, audit directories, locked winner and RGB inference contract to Rana and Basmala after coordination. Repeat CLI regression and validation benchmarking with fresh outputs. Lock the model, adapter and evaluation protocol before a single official test evaluation. Do not tune on test results. Publish no unmeasured figures or metrics.

## 10. Git diff and stopping point

The fast-forward in section 1 is upstream work. Relative to the synchronized commit, the sole local addition is `docs/rawan_resnet50_migration_plan.md`, untracked and unstaged. `git diff --stat` and `git diff --cached --stat` are empty because they omit this untracked file. No local changes to model code, team files, configs, notebooks, historical checkpoints, reports or training results. No training launch, implementation, push or external handoff. Stage 2 requires Rawan's approval.
