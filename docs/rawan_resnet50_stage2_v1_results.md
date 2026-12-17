# Stage 2 · ResNet50 V1 implementation and smoke results

> Historical development record. Earlier pending decisions and commands describe this stage only. See [full training and V4 selection](rawan_resnet50_stage4_full_results.md), [completed integration](rawan_resnet50_stage5_integration_results.md) and [archived recipes, scripts and notebooks](https://github.com/RawanHanyy/deep-learning-from-pixels-to-language/tree/archive/rawan-resnet18-colorization). Reproduction commands outside the verified examples remain unverified in the current tree.

16 December 2026 • From Pixels to Language • Rawan

**V1 passed the CUDA training and checkpoint checks.** Batch 8 is the recommended starting point for the approved recipe on this machine. Only four individual optimizer probes and a separate one-epoch smoke run used the trained encoder. There is no corrected full-validation score, ranking or trained 15-epoch model. Full training awaits approval.

## Scope and changes

Branch `rawan/resnet50-colorization-correction` remained at `2bf30b4b8040aceabf9cc1f9e7a2649491717dd4`. Initially only the untracked [Stage 1 plan](rawan_resnet50_migration_plan.md) was present in Git status. The sandbox account cannot inspect the existing pytest cache. Tests used fresh temporary directories. The Phase 1 pipeline, encoders, decoders, registry, CLI, benchmarking, captioning and later colorization versions remain unchanged.

| File | Stage 2 change and reason |
|---|---|
| `configs/colorization_resnet50_v1.yaml` | Added the pinned V1 recipe with separate smoke and full budgets. |
| `src/training/colorization.py` | Modified the existing V1 trainer to share `fit_v1` and `v1_loss`. Optional provenance enables finite-value checks, timing and logging without changing the historical call signature or checkpoint schema. |
| `src/training/colorization_preflight.py` | Added checkpoint, ordered split, dataset, loader and run destination checks for opt-in use. |
| `src/training/colorization_resnet50_v1.py` | Added V1 setup, protected execution, manifest, live MLflow tracking and strict reload. A full request requires `mode="full"` and `allow_full=True`. |
| `scripts/probe_colorization_resnet50_v1.py` | Added repeatable FP32 checks through the first optimizer step. No probe checkpoints are retained. |
| `tests/test_colorization_resnet50.py` | Added 17 offline cases, including negative cases and historical call compatibility. |
| [01 · V1 experiment](../notebooks/colorization/resnet50/01_rawan_colorization.ipynb) | Added paired data, configuration, optional execution and saved prediction walkthrough. |
| [02 · V1 audit](../notebooks/colorization/resnet50/02_rawan_colorization_v1_quality_audit.ipynb) | Added a read-only smoke check and a separately gated full RGB audit. |
| `docs/rawan_resnet50_stage2_v1_results.md` | Added this record of measurements, limitations and remaining decisions. |

## Verified starting point

The verified files below are local under `outputs/runs/transfer_resnet50_finetune_4/`. The model name, run, normalization and original best epoch were checked along with the file hashes. The classifier's selected epoch is 19 zero-based, or epoch 20, with 623/800 validation predictions correct.

| File | SHA-256 |
|---|---|
| `best.pt` | `edfef8da12787b10e95d8812922107571bc4866507b44fb62f926bbea036ffb5` |
| `encoder_best.pt` | `09fdbb8c8159a0fc708019bf135f4cbd63415fbde5c7e9f76bf421911d526c75` |

Removing the `encoder.` prefix from the classifier yielded **318/318 identical finite state entries**. The existing model builder strictly loads the export, and the runner compares the instantiated encoder with it before optimization and at each epoch boundary. No fallback weights, Phase 1 retraining or test data were used.

The shared `outputs/splits/split_seed42_val0.15.json` had SHA-256 `c11f5c478321196c9d66a78bbf2c4cde843a7b9f6c0985dd1ad259abb95383c1`. The canonical compact JSON array of ordered train and validation lists hashed to `4087993a518f257fecd9b0c963795b001b56d23c5d7a0cfe58ebc1e5c7b623e3`. Verification enforces 5,194 and 800 indices covering 0–5,993 exactly once, with the original order. The cached `Multimodal-Fatima/CUB_train` fingerprint is `a25369cc2e51165b`. The runner checks each loader's actual prefix, size, fingerprint and augmentation setting. Use this cache offline. A fingerprint mismatch should be investigated before proceeding.

## V1 architecture and checks

- Input is center-padded 224 × 224 RGB with a training-only random horizontal mirror before grayscale conversion. Luma is 0.299R + 0.587G + 0.114B. Repeat gray across three channels, then apply means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Supervision is RGB in [0,1]. The normalized input is allowed outside that range.
- The frozen ResNet50 emitted [B,C,H,W] stages with C × H × W equal to 64×112×112, 256×56×56, 512×28×28, 1024×14×14 and 2048×7×7. Existing U-Net blocks concatenate skips with bilinearly upsampled features and emit 128, 64, 32 and 32 channels. The sigmoid RGB output and target were both [B,3,224,224]. Gray was [B,1,224,224].
- **27,748,547 total parameters** comprise 23,508,032 frozen encoder and 4,240,515 trainable decoder parameters. Zero encoder parameters are trainable. All 159 encoder parameter tensors and 159 BatchNorm buffers including means, variances and counters stayed identical after each probe. BatchNorm stayed in evaluation mode during decoder training. No encoder gradients appeared.
- Seed 42, CUDA FP32, zero workers, AdamW, decoder LR 0.001, weight decay 0.0001. Loss is RGB L1 + 0.2 MSE. Strictly lower validation RGB MAE replaces a run's best checkpoint. Every new run starts from the verified encoder with a fresh decoder. Existing directories are refused. A fixed seed alone cannot guarantee cross-machine bitwise determinism.

### Measured first-step probes

Each row used a fresh model and one optimizer step. Every forward result was finite, every decoder gradient tensor had a finite positive norm, and 28/28 decoder parameter tensors changed each time. Grayscale alignment and stand-alone preprocessing equality passed. Memory is PyTorch CUDA peak usage through the first AdamW step, including the model and optimizer state. It excludes some driver allocations. The first row includes CUDA warm-up.

| Batch | Output min–max | Loss | Decoder gradient L2 | Allocated MiB | Reserved MiB | Step seconds |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 0.23612–0.83454 | 0.124425 | 0.301048 | 178.30 | 214 | 6.187 |
| 2 | 0.26151–0.79787 | 0.171794 | 0.619526 | 248.13 | 288 | 0.546 |
| 4 | 0.27632–0.82833 | 0.184168 | 0.557319 | 387.73 | 490 | 0.200 |
| 8 | 0.23702–0.83065 | 0.232682 | 0.644564 | 669.26 | 832 | 0.442 |

## One-epoch smoke only

**32 training images, 8 validation images, batch 8, four optimizer steps.** The loader uses the first IDs from the ordered split. The validation IDs were 15, 17, 23, 27, 30, 35, 50 and 56. This small, class-ordered sample checks execution. It cannot establish quality across 200 species or support a comparison with historical models.

| Epoch 1 only | RGB MAE | RGB MSE | Pooled PSNR (dB) |
|---|---:|---:|---:|
| Smoke train | 0.1448022797703743 | 0.03947788989171386 | 14.036460685879035 |
| Smoke validation | 0.09366097301244736 | 0.01717972569167614 | 17.649837748204032 |

**Reload.** After checking the checkpoint digest and metadata, strict load and evaluation reproduced the eight-image MAE exactly. On ID 15, independent preprocessing produced a tensor identical to the dataset input. Single-image inference was finite, with RGB values from 0.373627 to 0.905851 and maximum absolute difference 1.79e-7 from batched prediction. The historical `transfer18_finetune_rawan_full_v1/best.pt` also loaded strictly and returned a finite prediction through its original RGB builder.

### Local artifacts

Run directory `outputs/colorization/resnet50/v1/smoke/v1-20261216-01/` contains the following files.

- (local `outputs/colorization/resnet50/v1/smoke/v1-20261216-01/best.pt`) — 111,318,067 bytes. SHA-256 `c362e8cee827b51d00405727e11a0c0d23929e6b54fb260cc29dc1a759505560`. Includes all original keys plus `experiment` and `provenance`. Its encoder reference is repository-relative. Run legacy path-based consumers from the project root.
- (local `outputs/colorization/resnet50/v1/smoke/v1-20261216-01/history.csv`) — one epoch with six metrics.
- (local `outputs/colorization/resnet50/v1/smoke/v1-20261216-01/manifest.json`) — complete status, config, source hashes, environment, data identity, timing, memory, checkpoint hash and run IDs.

The live MLflow experiment `Rawan_Colorization_ResNet50` uses **its own SQLite store** at `outputs/colorization/resnet50/mlflow.db`. The default historical UI store will not show this run. The run `R50_V1_RGB_frozen_smoke_v1-20261216-01` has ID `27644ea540774944a246830c98a81a8f` and status FINISHED. A read-only SQL check matched the configuration and all six metrics to disk. Copies of the history and manifest under `outputs/colorization/resnet50/mlruns/27644ea540774944a246830c98a81a8f/artifacts/` matched byte for byte. MLflow records the weight path and digest without duplicating the checkpoint. These generated files are ignored by Git.

## Capacity and timing

**Measured on this computer.** Python 3.12.10, torch 2.14.1+cu126, torchvision 0.29.1+cu126, CUDA 12.6, NVIDIA GTX 1650, driver 592.82. Before training, NVIDIA reported 3,935 MiB free of 4,096 MiB. E had 15.22 GiB free and C had 16.27 GiB. The one-epoch smoke peaked at **700.15 MiB allocated and 1,052 MiB reserved**. Batch 8 retains the historical V1 batch size and has ample measured headroom for this frozen model. No larger batch was tested.

| Measured interval | Elapsed | Throughput |
|---|---:|---:|
| Four training batches including warm-up | 1.4101 s | 22.69 images/s |
| First training batch | 0.9122 s | 8.77 images/s |
| Remaining three training batches | 0.4978 s | 48.21 images/s |
| One validation batch | 0.1360 s | 58.80 images/s |
| Total timed fit including logging and checkpoint write | 6.5129 s | Includes overhead |

The fit timer excludes preflight, model construction, initial SQLite schema setup and final artifact registration. This first launch spent additional time initializing the new database.

**Estimate for 15 epochs.** Applying `15 × (5194 / training rate + 800 / validation rate)` gives about 30.3 minutes at the short warm rate or 60.6 minutes using the rate including startup. Budget **roughly 35–70 minutes** with logging and checkpoint overhead, then revise after the first complete epoch. The estimate is sensitive to image decoding, sustained thermals, disk activity and other GPU use. Three warm training batches and one validation batch are a weak basis for prediction. No full epoch on 5,194 images has been measured.

**Storage estimate.** The smoke checkpoint occupies 106.16 MiB. The isolated SQLite file was 954,368 bytes after the first run. With one retained best checkpoint, full V1 should need approximately another 106 MiB for weights. Allow at least 250 MiB of additional working space for V1 including logs, figures and a possible safety copy. Independent reruns require separate space. Recheck capacity before subsequent experiments.

## Verification and reproduction

The existing Python 3.14 interpreter with nbformat 5.10.0 parsed and validated both new v4.5 notebooks. Each has five Markdown and five code cells. Separate fresh project kernels executed all ten code cells successfully from `notebooks/colorization/resnet50/`. Saved notebooks have empty outputs by design. Both training switches and full-audit writing default to false. The audit's per-image mean on the smoke IDs was 0.09366097673773766 versus 0.09366097301244736 for batch reduction, an absolute difference below 4e-9. Gray repetition scored 0.02461057 MAE on these eight images. After four steps the decoder still trailed that baseline on this subset. The notebook run issued a nonblocking IProgress warning and a local kernel transport warning. Both temporary kernels were shut down.

Run the checks below from the repository root with the cached data. The probe performs real one-step updates on disposable models. The test suite uses synthetic fixtures for optimization. The following commands never request full training.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:MPLBACKEND='Agg'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
.\.venv\Scripts\python.exe -B -m scripts.probe_colorization_resnet50_v1 --max-batch 8
.\.venv\Scripts\python.exe -B -m pytest tests -q -rs -p no:cacheprovider --tb=short --basetemp (Join-Path $env:TEMP ("rawan-stage2-" + [guid]::NewGuid().ToString("N")))
```

To reproduce the smoke run in a **new** directory, use `run_v1("smoke")` in `src.training.colorization_resnet50_v1` or turn on only `RUN_SMOKE` in notebook 01. Set the resulting ID in notebook 02 to inspect that run. The existing smoke directory will be refused by the trainer.

| Test scope | Passed | Skipped | Failed | Time |
|---|---:|---:|---:|---:|
| Stage 1 root baseline | 88 | 2 | 0 | 28.40 s |
| Stage 2 focused colorization, transfer, metrics and benchmark tests | 49 | 1 | 0 | 10.26 s |
| Stage 2 root suite including all 17 new cases | **105** | **2** | **0** | 23.37 s |

The optional scikit-image and pycocoevalcap cross-checks are still unavailable. Only the scikit-image check applies to the focused suite. The focused tests are part of the root count.

Coverage includes wrong file hash, wrong encoder name, source and normalization, altered BatchNorm buffers, missing keys, incompatible two-channel state, duplicate, overlapping, negative, out-of-range and reordered indices, changed dataset fingerprint, invalid batch, occupied destination, directory escape, smoke/full separation and legacy training compatibility.

## Integration and next decision

1. **V1** — No technical blocker was found for starting a separately approved full run at batch 8. Keep the smoke artifacts, use a fresh full ID and start with the original Phase 1 export. Verify first-epoch resources, then run the full 800-image audit on the validation-selected checkpoint. Neither the full training path nor full audit has been exercised here.
2. **V2** — After approval, retain the frozen encoder and RGB path. Add the historical 0.3 centered-channel L1 term and verify the loss and metadata with independent smoke runs.
3. **V3** — Reload the same starting export, unfreeze only for this version and verify encoder updates with distinct 1e-5 and 1e-3 learning rates. Probe from batch 1 because frozen V1 memory measurements do not apply to end-to-end fine-tuning.
4. **V4** — Reload and freeze the export, retain the two-channel Lab head and reconstruct RGB using input gray. Test its adapter, gradients and normalization separately. Coordinate the benchmark's existing RGB-only loader issue with Basmala.
5. **Team handoff** — Rana's active CLI still dispatches V4 only. Use the dedicated V1 runner for now. Coordinate future RGB routing, portable checkpoint paths and any separate tuning study. Basmala's benchmark and missing root Phase 2 entry point remain unchanged. Compare corrected models using lowest full-validation RGB MAE, supported by pooled PSNR, quality diagnostics and the fixed 16 images. Keep the official test set reserved until the winner and evaluation protocol are locked.

## Git and preservation

`git diff --numstat` showed 36 insertions and 6 deletions in `src/training/colorization.py`. Eight new Stage 2 files are untracked, including this report. The pre-existing untracked Stage 1 plan is unchanged. No staged edits, commits or pushes. The only persistent experiment outputs are in the ignored `outputs/colorization/resnet50/` tree.

Before and after execution, the aggregate SHA-256 over sorted per-file hashes of 74 preserved files was `785b9a9c4de0aa9149b2405b0a0d0747a43eeeabe9c3225db207273aa7b7d13d`. This covered the plan, nine original notebooks, historical colorization outputs, tracked colorization figures, original MLflow database and experiment 4 artifacts. Source hashes recorded in the smoke manifest also matched the files on disk. No historical output was replaced. No later experiment was implemented or trained.
