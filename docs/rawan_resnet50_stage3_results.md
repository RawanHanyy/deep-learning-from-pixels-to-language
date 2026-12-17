# Stage 3 · ResNet50 colorization V2, V3 and V4

> Historical development record. Earlier pending decisions and commands describe this stage only. See [full training and V4 selection](rawan_resnet50_stage4_full_results.md), [completed integration](rawan_resnet50_stage5_integration_results.md) and [archived recipes, scripts and notebooks](https://github.com/RawanHanyy/deep-learning-from-pixels-to-language/tree/archive/rawan-resnet18-colorization). Reproduction commands outside the verified examples remain unverified in the current tree.

16 December 2026 • From Pixels to Language • Rawan

**Decision pending.** The three new variants passed serial FP32 optimizer probes and separate one-epoch smoke runs. Batch 8 is a feasible common starting point on this GTX 1650. Adopting it for full V3 and V4 would change their historical batch size of 4. Full training requires approval. The comparison is **not ready** because no corrected full runs exist. There is no selected model.

## 1. Scope and preservation

Branch `rawan/resnet50-colorization-correction` stayed at `2bf30b4b8040aceabf9cc1f9e7a2649491717dd4`. The Stage 1 and 2 working tree was present at the start. This stage added 15 files and modified one existing file.

| File | Change |
|---|---|
| `src/training/colorization_v2.py` | Extracted the existing centered-channel expression into `centered_channel_l1`, also called by the historical trainer. Its API, coefficients and checkpoint format are unchanged. |
| `src/training/colorization_resnet50.py` | Added the shared V2–V4 setup, loss routing, optimizer checks, train/validation loop, live tracking and strict reload. Reuses the V1 recipe checks, preflight, historical model builders, V3 optimizer and V4 loss. |
| `scripts/probe_colorization_resnet50.py` | Added serial first-step checks and staged CUDA peak measurements. |
| `src/evaluation/colorization_resnet50_comparison.py` | Added the four-run eligibility checks, fresh shared validation pass, paired bootstrap and gallery predictions for notebook 09. |
| `configs/colorization_resnet50_v2.yaml` | Added frozen RGB with centered-channel loss, default batch 8. |
| `configs/colorization_resnet50_v3.yaml` | Added end-to-end RGB with two learning rates, default batch 4. |
| `configs/colorization_resnet50_v4.yaml` | Added frozen Lab with reconstructed RGB supervision, default batch 4. |
| `tests/test_colorization_resnet50_variants.py` | Added 15 offline regression cases. |
| `docs/rawan_resnet50_stage3_results.md` | Added this evidence and launch guide. |

The remaining seven additions are in `notebooks/colorization/resnet50/`.

- [03_rawan_colorization_v2.ipynb](../notebooks/colorization/resnet50/03_rawan_colorization_v2.ipynb)
- [04_rawan_colorization_v2_quality_audit.ipynb](../notebooks/colorization/resnet50/04_rawan_colorization_v2_quality_audit.ipynb)
- [05_rawan_colorization_v3.ipynb](../notebooks/colorization/resnet50/05_rawan_colorization_v3.ipynb)
- [06_rawan_colorization_v3_quality_audit.ipynb](../notebooks/colorization/resnet50/06_rawan_colorization_v3_quality_audit.ipynb)
- [07_rawan_colorization_v4.ipynb](../notebooks/colorization/resnet50/07_rawan_colorization_v4.ipynb)
- [08_rawan_colorization_v4_quality_audit.ipynb](../notebooks/colorization/resnet50/08_rawan_colorization_v4_quality_audit.ipynb)
- [09_rawan_colorization_v1_v2_v3_v4_comparison.ipynb](../notebooks/colorization/resnet50/09_rawan_colorization_v1_v2_v3_v4_comparison.ipynb)

**Git checks.** The Stage 3 tracked delta is 8 insertions and 3 deletions in `src/training/colorization_v2.py`. The earlier 36 insertions and 6 deletions in `src/training/colorization.py` remain from Stage 2. Untracked additions are omitted by ordinary `git diff`. The staged diff was empty and `git diff --check` passed. The sandbox Git account reports an existing pytest cache access warning. No commits or pushes were made.

**Preservation checks before and after.** The aggregate SHA-256 of the sorted individual file digests for the same 74 historical files was `785b9a9c4de0aa9149b2405b0a0d0747a43eeeabe9c3225db207273aa7b7d13d`. This includes the Stage 1 plan, historical notebooks, colorization outputs, tracked colorization figures, root MLflow database and experiment 4 artifacts. The corresponding digest for 14 V1 files was `5bb9d0356e5404b4980a3b9f8278826a77c75db025ed4525e1417c773db841d6`. It covers the Stage 2 report, trainer and preflight, config, probe, tests, two notebooks, smoke files and logged artifacts. The isolated database gained three runs. The V1 rows in runs, params, tags, metrics and latest_metrics retained digest `8095931e77341ebe2ef5e53ea51d4cc6649979063e7ecdc11c603f3c856dd554`. Neither team implementation was edited.

## 2. Inputs and experimental controls

Every launch independently reads `outputs/runs/transfer_resnet50_finetune_4/encoder_best.pt`. No variant starts from another colorizer. The Stage 2 preflight rechecks the trained 200-class ResNet50, source run, best epoch 19 zero-based, original score, normalization, strict state and hashes. All 318 initial encoder tensors and buffers match the selected classifier exactly.

| Evidence | Verified value |
|---|---|
| Phase 1 `encoder_best.pt` SHA-256 | `09fdbb8c8159a0fc708019bf135f4cbd63415fbde5c7e9f76bf421911d526c75` |
| Phase 1 `best.pt` SHA-256 in the same directory | `edfef8da12787b10e95d8812922107571bc4866507b44fb62f926bbea036ffb5` |
| Cached dataset | `Multimodal-Fatima/CUB_train`, fingerprint `a25369cc2e51165b` |
| `outputs/splits/split_seed42_val0.15.json` SHA-256 | `c11f5c478321196c9d66a78bbf2c4cde843a7b9f6c0985dd1ad259abb95383c1` |
| Ordered index digest | `4087993a518f257fecd9b0c963795b001b56d23c5d7a0cfe58ebc1e5c7b623e3`, 5,194 training and 800 validation indices with exact coverage and no overlap |

All examples use a proportional resize and center padding to 224×224. Training alone permits a horizontal flip before the paired grayscale conversion. Gray is 0.299R + 0.587G + 0.114B. Normalize its three repeated channels with mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225). Keep the underlying gray and RGB targets in [0,1]. All loaders exclude the official test set.

## 3. Architectures and objectives

All versions use five ResNet50 feature widths (64, 256, 512, 1024, 2048), the existing bilinear U-Net skip decoder of width 128, and decoder block outputs (128, 64, 32, 32). All use seed 42, CUDA FP32, zero loader workers, AdamW with decoder LR 0.001 and weight decay 0.0001. The planned budget is 15 epochs. Each trainer saves the first epoch reaching the lowest validation RGB MAE.

| Version | Encoder and head | Trainable | Frozen | Total | Gradient clipping |
|---|---|---:|---:|---:|---|
| V1 | Frozen, sigmoid RGB | 4,240,515 | 23,508,032 | 27,748,547 | None |
| V2 | Frozen, sigmoid RGB | 4,240,515 | 23,508,032 | 27,748,547 | None |
| V3 | End-to-end, sigmoid RGB | 27,748,547 | 0 | 27,748,547 | Joint norm 5 |
| V4 | Frozen, tanh normalized Lab ab | 4,240,482 | 23,508,032 | 27,748,514 | Decoder norm 5 |

For RGB prediction P and reference Y, let C(X) subtract each pixel's channel mean from each channel. L1 and MSE are elementwise means over the batch, spatial dimensions and channels.

- **V1** minimizes `L1(P,Y) + 0.2 MSE(P,Y)`.
- **V2** adds `0.3 L1(C(P),C(Y))` to V1. The helper preserves the original `mean(dim=1, keepdim=True)` subtraction. Exact tensor equality with the expression from the Git base passed in all four probes.
- **V3** uses the V1 objective. The historical `make_optimizer` separates 23,508,032 encoder parameters at 0.00001 from 4,240,515 decoder parameters at 0.001. Membership, learning rates, decay, disjointness and exhaustive coverage were checked. The historical `model.train(split == "train")` policy updates the encoder's BatchNorm running statistics during training and uses them in validation. Loading the selected colorization state must preserve these updates.
- **V4** minimizes `L1(A, ab(Y)/128) + 0.2 L1(P,Y)`. A is the normalized two-channel prediction. P is `lab_to_rgb(concat(gray_to_l(input_gray), 128 A))` with visible RGB clamping. Target RGB supplies supervised chroma and RGB error. At inference, `RGBAdapter` recovers gray from the normalized input. It never takes the target or interprets raw ab as RGB.

## 4. Measured GPU and optimizer checks

The existing environment used Python 3.12.10, torch 2.14.1+cu126, torchvision 0.29.1+cu126 and CUDA 12.6. The GTX 1650 initially reported 3,935 MiB free of 4,096 MiB and zero utilization. Initial free space was about 19.93 GiB on E and 16.25 GiB on C.

V3 ran first, then V2 and V4. Each version started at batch 1. The probe released model and optimizer references, collected garbage and emptied unused CUDA cache between sizes. It proceeded to the next doubling only if twice the previous peak reservation fit within 85% of current free device memory. Each version ran in its own process. No experiments shared the GPU concurrently.

**Cumulative peaks in MiB, allocated / reserved.** Forward includes the loss. Backward and AdamW step columns report the peak reached up to that point. The allocator can reuse reserved blocks. These figures exclude some device and driver overhead. Times include synchronization and diagnostics, and the first probe may include warm-up. Gradient columns give pre-clipping L2 norms.

| Version | Batch | Forward | Backward | First AdamW step | Seconds | Decoder | Encoder |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 | 1 | 159.84 / 214 | 178.30 / 214 | 178.30 / 214 | 0.378 | 0.31973 | — |
| V2 | 2 | 197.07 / 230 | 248.13 / 288 | 248.13 / 288 | 0.049 | 0.65623 | — |
| V2 | 4 | 288.97 / 326 | 387.73 / 490 | 387.73 / 490 | 0.072 | 0.59196 | — |
| V2 | 8 | 469.02 / 508 | 669.26 / 832 | 669.26 / 832 | 0.115 | 0.65501 | — |
| V3 | 1 | 232.08 / 288 | 286.20 / 310 | 491.72 / 518 | 1.870 | 0.32973 | 0.02969 |
| V3 | 2 | 347.88 / 380 | 412.68 / 452 | 496.42 / 524 | 0.204 | 0.76219 | 0.08098 |
| V3 | 4 | 589.23 / 624 | 717.36 / 788 | 717.36 / 828 | 0.347 | 0.66998 | 0.05847 |
| V3 | 8 | 1071.51 / 1122 | 1329.03 / 1450 | 1329.03 / 1500 | 0.310 | 0.76059 | 0.07254 |
| V4 | 1 | 159.84 / 216 | 178.69 / 216 | 178.69 / 216 | 0.430 | 2.20851 | — |
| V4 | 2 | 195.51 / 236 | 249.19 / 292 | 249.19 / 292 | 0.097 | 2.20216 | — |
| V4 | 4 | 285.94 / 334 | 388.71 / 498 | 388.71 / 498 | 0.078 | 2.12215 | — |
| V4 | 8 | 466.02 / 508 | 672.32 / 832 | 672.32 / 832 | 0.149 | 2.08989 | — |

For reference the Stage 2 V1 step peaks at batches 1, 2, 4 and 8 were 178.30 / 214, 248.13 / 288, 387.73 / 490 and 669.26 / 832 MiB. Stage 2 measured through the optimizer step without separate intermediate snapshots.

**Updates and restoration.** All 12 probes produced finite three-channel RGB in [0,1] and changed 28/28 decoder parameter tensors. All 53 encoder BatchNorm modules followed the intended mode. V2 and V4 had no encoder gradients and exactly zero changed encoder parameters or buffers. V3 changed all 159 encoder parameter tensors and all 159 BatchNorm buffers. These counts were also confirmed after strict reload of the smoke checkpoints. The updated V3 state matched the saved weights entry by entry, while the initial state matched the Phase 1 export.

**V4 differentiation.** The raw [B,2,224,224] ranges stayed within [−1,1], with observed extrema −0.41366 and 0.97706. Independent gradient checks on a second graph after the measured step gave decoder norms of 6.679–7.437 from normalized chroma L1 and 3.837–4.689 from unweighted reconstructed RGB L1. Both terms reached the decoder. Direct reconstruction from input gray matched the adapter to within 9.62e-7 across probes.

## 5. Smoke evidence only

Each smoke run used the first 32 training and 8 validation examples for one epoch at batch 8. The four AdamW steps were independent of the earlier probe weights. Validation IDs were 15, 17, 23, 27, 30, 35, 50 and 56. The YAML defaults for V3 and V4 remain 4. The smoke commands explicitly passed `batch_size=8`, recorded in both manifests and checkpoints. V1 values are retained from Stage 2.

| Smoke run | Train objective | Train RGB MAE | Train pooled PSNR dB | Validation RGB MAE | Validation RGB MSE | Validation pooled PSNR dB |
|---|---:|---:|---:|---:|---:|---:|
| V1 | 0.152698 | 0.14480228 | 14.03646 | 0.09366097301244736 | 0.01717973 | 17.64984 |
| V2 | 0.165571 | 0.14379772 | 14.11759 | 0.09013619273900986 | 0.01636464 | 17.86094 |
| V3 | 0.156119 | 0.14794460 | 13.88591 | 0.08843054622411728 | 0.01574416 | 18.02881 |
| V4 | 0.144541 | 0.09434423 | 16.99169 | 0.08304092288017273 | 0.01075631 | 19.68337 |

V1's objective here is derived from its recorded train MAE and MSE. The raw objectives use different targets and coefficients. Gray repetition gave MAE 0.02461057 on this small class-ordered subset. These runs establish execution and checkpoint behavior only. No full-validation result or ranking follows from them.

The reloaded batch MAE exactly reproduced each recorded value using the training reduction. Per-image notebook means differed by less than 6e-9. Independently prepared image 15 matched the dataset input exactly. Maximum absolute single-image versus batch RGB differences were 1.79e-7 for V2 and V3 and 5.37e-7 for V4. Restored V4 direct reconstruction and the adapter differed by at most 5.97e-7. The actual historical ResNet18 V2, V3 and V4 checkpoints also loaded strictly through their historical builders and returned finite RGB predictions.

### Saved artifacts and tracking

Every relative path below starts at the repository root. The isolated store is `outputs/colorization/resnet50/mlflow.db`, experiment `Rawan_Colorization_ResNet50`. Each folder contains `best.pt`, `history.csv` and `manifest.json`. The checkpoint carries the starting identity, resolved configuration, method, optimizer groups, parameter counts and run IDs for the new versions. The manifest records the Git revision, relevant source hashes, environment, timing, memory and selected checkpoint digest. Source hashes distinguish the uncommitted working files from the base revision.

| Run | Local folder under `outputs/colorization/resnet50/` | MLflow ID | Checkpoint bytes | CSV / manifest bytes |
|---|---|---|---:|---:|
| V1 | v1/smoke/v1-20261216-01 (local `outputs/colorization/resnet50/v1/smoke/v1-20261216-01/manifest.json`) | `27644ea540774944a246830c98a81a8f` | 111,318,067 | 183 / 2,912 |
| V2 | v2/smoke/v2-20261216-01 (local `outputs/colorization/resnet50/v2/smoke/v2-20261216-01/manifest.json`) | `3c6282cd4a7e4b0f914bd2bf8351d6b2` | 111,318,579 | 318 / 4,540 |
| V3 | v3/smoke/v3-20261216-01 (local `outputs/colorization/resnet50/v3/smoke/v3-20261216-01/manifest.json`) | `33df77417db6485b8798be41e50e7c6a` | 111,318,643 | 245 / 4,671 |
| V4 | v4/smoke/v4-20261216-01 (local `outputs/colorization/resnet50/v4/smoke/v4-20261216-01/manifest.json`) | `a7d67c273c5d483d91337b400bacb44d` | 111,318,515 | 316 / 4,546 |

MLflow artifacts are under `outputs/colorization/resnet50/mlruns/<MLflow ID>/artifacts/`. All four runs were FINISHED. For each new run, read-only SQL checks matched its logged configuration and epoch metrics to the local files. History and manifest copies matched byte for byte. MLflow recorded the checkpoint path and hash without a second weights file.

| Selected smoke checkpoint | SHA-256 |
|---|---|
| V1 | `c362e8cee827b51d00405727e11a0c0d23929e6b54fb260cc29dc1a759505560` |
| V2 | `7c9ba0bce510bea981228fd38490202a1a48be07b16a4984e7650ced60f329ad` |
| V3 | `99763e07d25c74c7a26c5d931122d960179e6e8f811bf873c970bebbff4f67b2` |
| V4 | `9c9ffc3d6eb847dbf0cb7bdb9e0a35a8d371c5d3ff1080d2ed21042f2bfbe82b` |

## 6. Throughput and planning estimates

**Measured during the smoke runs.** Peak memory includes all four steps and validation. The fit timer includes checkpoint writing and metric logging. It excludes interpreter startup, preflight and final artifact registration. Warm rates use the last 24 images. Validation rates come from only one batch.

| Version | MiB allocated / reserved | Fit s | Train s | Validation s | Train images/s | Warm train images/s | Validation images/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | 700.15 / 1052 | 6.513 | 1.410 | 0.136 | 22.69 | 48.21 | 58.80 |
| V2 | 703.03 / 1052 | 2.178 | 1.162 | 0.144 | 27.54 | 55.48 | 55.42 |
| V3 | 1549.06 / 1726 | 1.978 | 1.619 | 0.105 | 19.77 | 29.92 | 75.93 |
| V4 | 703.47 / 1050 | 2.232 | 1.143 | 0.137 | 28.01 | 53.01 | 58.53 |

**Estimated 15-epoch duration at batch 8.** Applying `15 × (5194 / training rate + 800 / validation rate) / 60` gives these scenarios in minutes. The second scenario repeatedly includes the startup cost in its rate. Neither scenario is a confidence bound.

| Version | Warm-rate estimate | Estimate including first batch in rate |
|---|---:|---:|
| V1 | 30.3 min | 60.6 min |
| V2 | 27.0 min | 50.8 min |
| V3 | 46.0 min | 68.3 min |
| V4 | 27.9 min | 49.8 min |
| Total, sequential | 131.3 min | 229.5 min |

Allow roughly **2.5–4.5 hours** for training with overhead, plus audits and comparison. Re-estimate after the first complete epoch. Sustained thermal load, image decoding, GPU contention and filesystem speed could change the result substantially.

**Storage.** All four smoke folders plus the isolated store and artifacts measured 446,280,018 bytes (425.6 MiB), including 970,752 bytes for SQLite. Four additional best checkpoints of similar size would require about 425 MiB. That puts smoke plus full weights and current tracking at roughly 850 MiB before galleries, additional runs or backups. Allow 1–2 GiB additional working space for full runs, logs, audits and figures. Recheck free space before launch.

## 7. Notebook and regression checks

- JSON, Python syntax and nbformat 5.10.0 validation passed for all nine corrected v4.5 notebooks using the available Python 3.14 validator. Every new notebook ran in a separate fresh project `.venv` kernel from the deeper notebook folder. All 35 new code cells passed. Kernels were shut down sequentially. Stored notebook outputs remain empty.
- Training and full-audit switches default to false. The three audit notebooks used the saved eight-image smoke subsets without writing full audits. Notebook 09 reported missing full V1–V4 runs. It contains no training calls or historical substitutes. Full-run code paths remain unexercised.
- Focused tests passed with **64 passed, 1 optional skip, 0 failures** in 11.26 s. Root suite passed with **120 passed, 2 optional skips, 0 failures** in 24.38 s. The Stage 2 baseline was 105 passed and 2 skipped. The same optional scikit-image and pycocoevalcap checks are unavailable. No dependency or CUDA changes were made.
- Tests cover the exact objectives, both Lab gradient paths, RGB and Lab shapes, frozen buffers, V3 parameter groups and updates, strict reload including V3 state, legacy state dictionaries, tampering, wrong source, invalid indices, occupied directories, mode separation, missing full inputs and validation order. The real local checkpoint checks supplement synthetic tests.

### Comparison policy

Use notebooks 02, 04, 06 and 08 after their respective full runs. Set `MODE = "full"`, the exact `RUN_ID` and `WRITE_FULL_AUDIT = True` only for an approved audit. Each creates a new `audit_vN` folder and refuses an existing destination. Use the matching V4 Lab audit. The individual failure galleries include model-specific errors.

In 09, enter the four full folder IDs in `RUN_IDS`. The comparison verifies exact paths, completed budgets, source identity, preprocessing, history, selected epoch, checkpoint digest and strict state. It independently evaluates each model sequentially on one shared 800-image loader, checks ordered IDs, gray references, target diagnostics and saved MAE, then sorts by **lowest overall validation RGB MAE**. It displays results in memory. No ranking is written automatically.

Supporting evidence includes pooled PSNR (−10 log10 of mean MSE), mean per-image PSNR (mean of individual logarithmic scores), gray wins, channel-range diagnostics, largest errors, paired MAE differences against V1 and 2,000 paired bootstrap resamples at seed 42 with 95% percentile intervals. The original fixed gallery IDs remain 15, 569, 1100, 1642, 2166, 2719, 3276, 3830, 4351, 4894, 5448, 5992, 5039, 2041, 3705 and 2616. Inspect the gallery and color failures before sign-off. No smoke result is eligible.

## 8. Recommended launch after approval

**Proposed common batch size is 8.** This retains the historical V1 and V2 settings. V3 and V4 historically used 4. All four smoke runs at 8 fit, including V3 with 1,726 MiB reserved. Equal batch sizes align the number of optimizer steps and examples per step. Switching V3 and V4 from 4 to 8 gives 650 instead of 1,299 steps per full epoch. It changes gradient noise and the number of BatchNorm updates, particularly in the V3 encoder. Short smoke checks do not establish sustained stability. If preserving historical optimization is preferred, retain 8/8/4/4 and report the confound. No mixed precision, accumulation or architecture change is proposed.

**Recommended sequence** is V1 baseline, V2 loss control, V3 fine-tuning, then V4 Lab. Run one at a time. Inspect the first complete epoch for finite metrics, memory and timing. Stop on failed checks. Each full run must create a fresh ID and initialize independently. Use the printed directory for the corresponding audit. The following are future commands only. None were executed in Stage 3.

From the repository root, use these session settings.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:MPLBACKEND='Agg'
```

Run each command independently only after approval of full training and the batch-8 policy.

```powershell
.\.venv\Scripts\python.exe -B -u -c "from src.training.colorization_resnet50_v1 import run_v1; print(run_v1('full', batch_size=8, allow_full=True))"
.\.venv\Scripts\python.exe -B -u -c "from src.training.colorization_resnet50 import run; print(run('v2', 'full', batch_size=8, allow_full=True))"
.\.venv\Scripts\python.exe -B -u -c "from src.training.colorization_resnet50 import run; print(run('v3', 'full', batch_size=8, allow_full=True))"
.\.venv\Scripts\python.exe -B -u -c "from src.training.colorization_resnet50 import run; print(run('v4', 'full', batch_size=8, allow_full=True))"
```

For a probe only, use `.\.venv\Scripts\python.exe -B -m scripts.probe_colorization_resnet50 v3 --max-batch 8`, substituting v2 or v4 as appropriate. For a new smoke run, use `run("v3", "smoke", batch_size=8)` or its V2/V4 equivalent. IDs default to unique values. Do not reuse a completed run folder. The Windows loader needs write access to its normal Hugging Face cache lock. Full runs also require the Stage 2 isolated MLflow experiment and a Git working tree to record the revision.

## 9. Remaining issues and handoff

- **Rawan** — No blocking V2–V4 smoke failure remains. The outstanding decisions are full-training approval and the batch policy. Only full training and validation can establish convergence, meaningful color quality and the recommended version. No test data were accessed.
- **Rana** — The existing CLI still dispatches V4 only. Use the dedicated runners until coordinated RGB routing is available. Any optimization study needs its own identity and output directory. The V3 loader must restore the trained encoder state. The current CLI and optimization work were left intact.
- **Basmala** — The existing benchmark reconstructs an RGB head for V4 and still requires a Lab-aware loading route plus RGB reconstruction. The guide's root `src/evaluation/phase2_cli.py` entry point is still missing. Keep these as separate integration issues. Supply verified checkpoint paths, histories, manifests and normalization to the benchmark after full validation. Clearly label pooled versus mean-image PSNR. Reserve the official evaluation for a locked model and protocol.
