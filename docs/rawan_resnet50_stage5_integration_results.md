# Stage 5 · ResNet50 CLI integration and validation benchmark

> This record describes the Stage 5 snapshot. Subsequent cleanup transferred Basmala’s parser to the root and retained the nested entry point as a wrapper. [Current handoff](team_integration_changes.md) · [Historical snapshot](https://github.com/RawanHanyy/deep-learning-from-pixels-to-language/tree/archive/rawan-resnet18-colorization).

Rawan Hany Shaker Hussien · From Pixels to Language · CSE 485 / CSE 488 · December 2026

**V4 remains locked at epoch 12.** The control is `outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt`, SHA-256 `8004025297adbc89379098470b055d070e73422182ff6a94da74c0bd68fe2200`. Its Stage 4 validation RGB MAE is **0.03421145** and pooled PSNR is **23.8877 dB**. The benchmark uses it as the reference. No neural colorizer was trained, tuned or reselected. No official test data were opened.

[Benchmark figures](../reports/figures/colorization_resnet50_stage5/) · [Generated benchmark section](../reports/colorization_resnet50_validation_benchmark.md) · [Stage 4 results](rawan_resnet50_stage4_full_results.md) · [Model handoff](rawan_resnet50_team_handoff.md)

## 1. Scope and requirements

Work started from the clean branch `rawan/phase2-integration-fixes` at `5f0f9b739fa4333add50605671fa4d5c978522af`, the verified PR #23 merge. This follows Rawan’s updated branch instruction. The integration branch was approved separately for publication after validation.

The requirements below follow Rawan’s confirmed reading of *Deep Learning - Final Project.pdf*, Ain Shams University, Faculty of Engineering. The repository contains the team’s implementation guides. The official brief itself was not available in the working tree.

| Brief | Stage 5 response |
|---|---|
| §§5.2–5.4, 6.2.1 | Reuse the Phase 1 encoder and existing paired data, training and evaluation modules. Expose training and single-image inference through Python CLI commands. Keep the executed notebooks for demonstration and experiments. |
| §5.7 | Preserve all eight isolated MLflow runs and their logged metrics and checkpoint references. The four full-run curves, manifests and histories remain available. Stage 5 is inference and evaluation only, with separate summaries, IDs and logs. |
| §5.8 | Phase 2 tuning and Optuna are optional. Leave the existing classification grid/random searches intact. |
| §§5.9–5.11 | Retain paired examples and learning curves, run the existing metrics and compare the selected model with an open-source system on the same 800 images. No additional perceptual study. |
| §§7–8 | Document setup, commands, results, limits and attribution. Final packaging and publication remain separate. |

## 2. Rana’s CLI and Rawan’s integration changes

The original `src/cli.py` defined the colorization training and evaluation functions twice and registered the colorization task twice. The later definitions were active. Training rejected every version except V4. Prediction and evaluation always used Lab. The legacy V4 YAML used a missing encoder location and a filename as its output directory. The baseline YAML contained a placeholder. Historical recipes remain intact.

- Consolidated one dispatch entry and one handler per action. Training checks the requested version and YAML against the existing corrected recipes. Missing version in the V1 recipe maps to V1. V1 calls `run_v1` and V2–V4 call `run`. The legacy V4 interface still requires valid paths and an unused output folder.
- The corrected CLI requires `--mode`. Full training also requires `--allow-full`. All four verified full-mode commands used `--dry-run`. Dispatch to actual trainer call signatures was tested with mocked runners. No optimizer step or new training run was created.
- Kept Rana’s image loading, resizing, grayscale conversion and output representation. The shared adapter checks the version, experiment method, freeze policy, encoder, normalization, split and corrected manifest through the existing loaders. V1–V3 retain their sigmoid RGB head. V3 reloads all encoder and BatchNorm entries. V4 reconstructs RGB from predicted ab and input gray via `RGBAdapter`. The RGB target never supplies lightness.
- Corrected full-run folders require `best.pt` and the corresponding `manifest.json`. Keep the verified Phase 1 files at the paths in the [handoff](rawan_resnet50_team_handoff.md). Historic Windows encoder references can resolve from a repository-relative `outputs/` suffix. Legacy V1 lacks a method tag and V2 is recognized by its centered loss metadata. Model loads use restricted weight deserialization, strict state restoration and finite RGB checks.
- Single-task audits require explicit `--split val`. RGB and Lab use their original audit functions. Explicit output paths must be unused. Classification and captioning task registrations are unchanged. The brief does not require batch prediction.

## 3. Executed CLI checks

Run PowerShell from the repository root. The local environment used Python 3.12.10, torch 2.14.1+cu126, CUDA 12.6, a GTX 1650 and the existing offline CUB_train cache. No changes to PyTorch or CUDA were made.

The following commands were executed successfully. The original destination now contains evidence. For a reproduction choose a new folder in both blocks. For a live demonstration use the short inference command at the end of this document.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:PYTHONUTF8='1'
$env:MPLBACKEND='Agg'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR='false'
@'
from pathlib import Path
from src.training.colorization_resnet50 import verified_loaders,v1
from src.data.image_processing import to_pil_image
_,val=verified_loaders(v1.resolve_config("full"))
idx=1642
assert idx in val.dataset.indices
out=Path("outputs/evaluation/rawan_resnet50_stage5")
out.mkdir(parents=True,exist_ok=False)
to_pil_image(val.dataset.ds[idx]["image"]).convert("RGB").save(out/"val_1642.png")
print("Saved validation input",idx,flush=True)
'@ | .\.venv\Scripts\python.exe -B -
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
```

The input is the original validation photograph at dataset index 1642. The shared preprocessing creates its grayscale input. The following loop covers V1–V4.

```powershell
$out = "outputs/evaluation/rawan_resnet50_stage5"
$encoder = "outputs/runs/transfer_resnet50_finetune_4/encoder_best.pt"
foreach ($v in "v1","v2","v3","v4") {
    $ck = "outputs/colorization/resnet50/$v/full/$v-r50-20261216-01/best.pt"
    .\.venv\Scripts\python.exe -B -m src.cli train --task colorization --config "configs/colorization_resnet50_$v.yaml" --version $v --mode full --allow-full --dry-run
    if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
    .\.venv\Scripts\python.exe -B -m src.cli predict --task colorization --version $v --checkpoint $ck --encoder-checkpoint $encoder --image "$out/val_1642.png" --output "$out/$v.png" --device cuda
    if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
    .\.venv\Scripts\python.exe -B -m src.cli evaluate --task colorization --version $v --checkpoint $ck --encoder-checkpoint $encoder --split val --split-file outputs/splits/split_seed42_val0.15.json --batch-size 8 --device cuda --output "$out/audit_$v"
    if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
}
```

`python -m src.cli train --help`, `predict --help` and `evaluate --help` passed, as did help for all three Phase 2 subcommands. A full training request without `--allow-full` exited before training. Requests for V2 with V1, V3 with V2, V4 with V3 and V1 with V4 all failed explicitly and produced no image.

| Version | Epoch | Direct RGB min / max on ID 1642 | Maximum saved PNG difference in 8-bit levels | Audited images |
|---|---:|---:|---:|---:|
| V1 | 15 | 0.033364 / 0.991033 | 0 | 800 |
| V2 | 15 | 0.041103 / 0.993103 | 0 | 800 |
| V3 | 11 | 0.058586 / 0.982216 | 0 | 800 |
| V4 | 12 | 0.020781 / 1.000000 | 1 | 800 |

Each PNG is 224×224 RGB. Direct inference used the saved full model and identical preprocessing. V4’s explicit `rgb_from_ab` with the original input gray differed from the adapter by at most 4.77 × 10⁻⁷ before rounding. One channel value out of 150,528 differed by one 8-bit level. V1–V3 matched exactly. All 20 files in the four fresh `audit_vN/` folders matched Stage 4 byte for byte, including the per-image CSVs, summaries, selection files and figures. The four historical ResNet18 and four corrected ResNet50 checkpoints also produced finite [1,224,224,3] RGB in [0,1] using the benchmark loader. Each corrected restored state matched all saved parameter and buffer tensors.

## 4. Basmala’s benchmark and evaluation entry point

The original benchmark always built a three-channel RGB head and retried checkpoint loading without restrictions on any exception. V4 has two output channels. The original toolkit exposed a parser only inside `phase2_evaluation_basmala/`, defaulted to the official split, silently dropped earlier repeated model arguments and permitted existing output folders. The report labeled mean per-image PSNR generically.

The root `python -m src.evaluation.phase2_cli` now exposes Basmala’s existing parser and caption, colorization and report functions. Run from the repository root so the integrated evaluation modules resolve. The root wrapper imports the toolkit directly, avoiding a second parser. Model labels and history arguments accumulate, duplicate labels are rejected, and validation and official splits require an explicit choice. The combined scripts require a fresh destination and an explicit split. They were syntax checked only. Caption training and evaluation were outside the integration run.

Basmala’s NumPy metric definitions, image-level comparisons, bootstrap routines and gallery selection are unchanged. The new model-loading route serves both CLI and benchmark. It verifies the shared split and fingerprint, rejects incompatible versions and normalizations, and checks finite unit-range RGB with channels last for scoring. The four resident ResNet50 colorizers run one forward pass at a time per batch. The redundant CPU state copies are discarded after restoration. The external model uses its original CPU implementation. The driver writes the baseline training IDs, seed and learned chroma values and saves all metric means in the table. Report output requires a new destination.

### External reference and reproducible setup

We ran [Zhang, Isola and Efros, *Colorful Image Colorization* (ECCV 2016)](https://richzhang.github.io/colorization/) using the [authors’ PyTorch code](https://github.com/richzhang/colorization/tree/4f6009ed1495b1300231ebeb41cc4015557ddef7) and Basmala’s `make_zhang_predictor`. We used the released ECCV16 weights without fine-tuning. The authors’ loader checked the hash prefix. The downloaded file `colorization_release_v2-9b330a0b.pth` had SHA-256 `9b330a0bae53f4ded77b1e23defbf78beaa09c10ebc4c4999e8e4f4a160b93f9`.

The clone and dependencies live under ignored outputs. They were absent initially. The published requirements now include scikit-image for fresh installations. The isolated setup below records the original run and can be skipped for packages already installed in the project environment. These installation commands are for a fresh setup only. Confirm the displayed Git revision is `4f6009ed1495b1300231ebeb41cc4015557ddef7` for an identical run. The unpinned supporting wheels resolved to imageio 2.38.2, tifffile 2026.12.12 and lazy-loader 0.6. The optional scikit-image version was pinned. We retained the project’s existing NumPy, SciPy, Pillow and PyTorch installations.

```powershell
$ErrorActionPreference="Stop"
$deps = "outputs/evaluation/stage5_dependencies"
if (Test-Path $deps) { throw "Choose a fresh dependency folder" }
git clone --depth 1 https://github.com/richzhang/colorization.git "$deps/colorization"
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
git -C "$deps/colorization" rev-parse HEAD
.\.venv\Scripts\python.exe -B -m pip install --disable-pip-version-check --no-deps --only-binary=:all: --target "$deps/packages" scikit-image==0.26.0 imageio tifffile lazy-loader
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
```

The following environment settings activate the isolated dependencies for one PowerShell session. The upstream loader downloads weights on first use. The verified run used the prefetched weights in `$env:TORCH_HOME/hub/checkpoints`. Use a new benchmark output path for any future rerun.

```powershell
$deps = "outputs/evaluation/stage5_dependencies"
$env:PYTHONPATH = (Resolve-Path "$deps/packages").Path
$env:TORCH_HOME = (Resolve-Path $deps).Path
$env:TORCH_FORCE_WEIGHTS_ONLY_LOAD = "1"
.\.venv\Scripts\python.exe -B -u -m src.evaluation.phase2_cli colorization --split val --reference V4 --device cuda --batch-size 8 --num-workers 0 --bootstrap 1000 --split-file outputs/splits/split_seed42_val0.15.json --model V1=outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/best.pt V2=outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/best.pt V3=outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/best.pt V4=outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt --history V1=outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/history.csv V2=outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/history.csv V3=outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/history.csv V4=outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/history.csv --zhang-repo outputs/evaluation/stage5_dependencies/colorization --zhang-variant eccv16 --output outputs/evaluation/rawan_resnet50_stage5/benchmark
```

The full run used 100 batches of eight validation images with all padding included. For each batch the external adapter repeats gray into RGB, rounds to 8-bit values, derives Lab lightness, uses the model’s 256×256 internal size and reconstructs at 224×224. The reference sees the same grayscale source images and metric code, with different internal processing and external ImageNet training. Some Lab-to-RGB conversions produced scikit-image warnings about negative Z values clipped to zero. We retained the authors’ conversion and verified finite, in-range RGB before scoring. No other external model was substituted.


## 5. Results on all 800 validation images

The benchmark and audits use `Multimodal-Fatima/CUB_train` fingerprint `a25369cc2e51165b` and the shared split with SHA-256 `c11f5c478321196c9d66a78bbf2c4cde843a7b9f6c0985dd1ad259abb95383c1`. All 800 validation indices matched the audit order. The per-image CSV (`colorization_per_image.csv`, local) contains 10 finite metrics per system per image. We checked its means against the summary (`colorization_summary.json`, local) and results CSV (`colorization_results.csv`, local). Pooled PSNR was independently recomputed from MSE.

Replicated gray needs no fitting. The other two local baselines use a constant mean Lab chroma pair (−2.14448, 6.47300) or the mean chroma in each of 20 lightness bins. Their shared training sample (`baseline_training.json`, local) contains 400 distinct training indices, drawn with PyTorch seed 42. Zero validation indices were present. The summary includes 95% image bootstrap intervals with 1,000 resamples and seed 0. Paired comparisons cover the three local baselines. The comparison with ECCV16 is descriptive.

### RGB fidelity and structure

| System | RGB MAE ↓ | RGB MSE ↓ | Pooled PSNR ↑ (dB) | Mean image PSNR ↑ (dB) | SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| V1 | 0.03651522 | 0.00431756 | 23.6476 | 25.2871 | 0.93019 |
| V2 | 0.03639142 | 0.00436394 | 23.6012 | 25.3734 | 0.92984 |
| V3 | 0.03774984 | 0.00448396 | 23.4834 | 25.1143 | 0.92374 |
| V4 | 0.03421145 | 0.00408536 | 23.8877 | 25.8725 | 0.94589 |
| Replicated gray | 0.04278351 | 0.00653253 | 21.8492 | 24.5770 | 0.94223 |
| Mean ab | 0.04554440 | 0.00607510 | 22.1645 | 24.3765 | 0.94162 |
| ab by lightness | 0.04249197 | 0.00592575 | 22.2726 | 24.6232 | 0.93748 |
| Zhang ECCV16 | 0.06574494 | 0.00932894 | 20.3017 | 20.9281 | 0.91384 |

MAE averages absolute channel errors in RGB scaled to [0,1]. MSE gives larger errors more weight. Pooled PSNR is −10 log₁₀ of the overall MSE. Mean image PSNR applies the logarithm to each image’s MSE first, then averages. SSIM measures local structural similarity. The common padded borders contribute to the errors and similarity scores, so these numbers describe the padded images.

### Chroma and color diagnostics

| System | ab RMSE ↓ | ΔE76 ↓ | Colorfulness | Absolute gap ↓ | Hue error (°) |
|---|---:|---:|---:|---:|---:|
| V1 | 14.1274 | 10.5292 | 22.6924 | 14.5876 | 30.25 |
| V2 | 14.1056 | 10.4776 | 20.4670 | 16.0585 | 28.82 |
| V3 | 14.3370 | 10.7914 | 20.8176 | 16.4908 | 31.23 |
| V4 | 14.0839 | 10.3666 | 21.8985 | 14.8958 | 29.84 |
| Replicated gray | 17.5224 | 13.1780 | 0.0000 | 34.5613 | 0.00 |
| Mean ab | 17.0279 | 14.3580 | 4.4654 | 30.1095 | 51.02 |
| ab by lightness | 16.6541 | 13.2165 | 10.8166 | 23.9749 | 51.05 |
| Zhang ECCV16 | 22.3118 | 19.4786 | 47.1066 | 18.7075 | 47.72 |

ab RMSE measures chroma error. ΔE76 measures Lab distance including lightness. The target’s mean colorfulness was 34.5613. The gap averages the absolute difference for each image. High colorfulness alone does not establish correct colors. Hue error compares the mean ab directions and is set to zero when either vector is almost neutral. In particular, the grayscale row’s zero hue error cannot be interpreted as accurate color.

V4 reduced RGB MAE by **20.04%** relative to grayscale and improved pooled PSNR by **2.0385 dB**. Its mean ab RMSE was 3.438 lower than grayscale (paired 95% interval 2.965 to 3.860). On 70.8% of the images V4 had lower ab RMSE. V1 had the smallest mean colorfulness gap and V2 had the lowest hue error among the four controlled runs.

Compared with ECCV16, V4 had 0.03153349 lower RGB MAE and 3.5860 dB higher pooled PSNR. V4 also had lower MSE, ab RMSE, ΔE76, colorfulness gap and hue error, and higher mean image PSNR and SSIM. V4 tended toward muted colors while ECCV16 exceeded the target’s mean colorfulness. These are reconstruction scores on the same CUB validation split used for model selection. Training data and input processing differ, so the comparison cannot establish general superiority or human preference.

### Agreement with Stage 4

Differences below are benchmark minus Stage 4 before display rounding. The acceptance limits were 2 × 10⁻⁶ absolute MAE, including each individual image, and 10⁻⁴ dB pooled PSNR. These allow for float32 model reductions, float64 NumPy scoring and V4’s reconstruction from normalized input. They are small compared with the observed differences between models. All four passed and all checkpoint digests and epochs agreed with their full-run records.

| Version | Stage 4 MAE | Δ MAE | Stage 4 pooled dB | Δ dB | Max absolute per-image MAE change |
|---|---:|---:|---:|---:|---:|
| V1 | 0.036515219301800246 | +6.621e-10 | 23.647618154505288 | -8.766e-8 | 1.042e-8 |
| V2 | 0.0363914183358429 | +4.222e-10 | 23.601208864057263 | -9.651e-8 | 1.065e-8 |
| V3 | 0.037749837327282876 | +8.910e-10 | 23.483380510830095 | -6.203e-8 | 1.085e-8 |
| V4 | 0.03421144992491463 | +6.259e-10 | 23.887697233738407 | -7.180e-8 | 9.465e-9 |

### Visual evidence

The [training and validation curves](../reports/figures/colorization_resnet50_stage5/colorization_training_curves.png) use the four saved 15-epoch histories. The [metric comparison](../reports/figures/colorization_resnet50_stage5/colorization_metrics.png) shows mean image PSNR. See also [V4 versus replicated gray](../reports/figures/colorization_resnet50_stage5/colorization_vs_grey.png).

The selection file (`colorization_failure_selection.json`, local) identifies validation examples chosen using V4’s metrics. The galleries compare inputs, predictions and ground truth for [lowest ab error](../reports/figures/colorization_resnet50_stage5/colorization_gallery_best.png), [largest ab error](../reports/figures/colorization_resnet50_stage5/colorization_gallery_largest_ab_error.png), [washed-out colors](../reports/figures/colorization_resnet50_stage5/colorization_gallery_washed_out.png) and [wrong hue](../reports/figures/colorization_resnet50_stage5/colorization_gallery_wrong_hue.png). These extremes illustrate strengths and failures. They do not estimate failure rates.

In image 1196, V4 closely preserves the dark bird against a nearly white background. In image 5039 it misses the bright yellow breast and vivid green foliage. In image 2908 it predicts a blue background where the reference is green. ECCV16 recovers more of the bird’s rust-colored breast in that example, but it also colors some neutral padding, visible in image 1196. Those border errors count in the reported scores.

## 6. Optimization and tracking

Rana’s classification search command continues to call `src.training.search.run_search`. Its grid and random spaces target classification, and its default runner calls `run_classification`. No project colorization search space, Optuna study, objective or tuned checkpoint was found in the working files, local outputs or MLflow experiments. Optuna was absent. The team handoff anticipated a tuned model, but §5.8 makes Phase 2 tuning optional. There is no missing mandatory optimization step. No new search, trial, architecture, tuning plan or selection process is needed for this stage.

The [Stage 4 run IDs and checkpoints](rawan_resnet50_stage4_full_results.md) remain the training records. The corrected tracker contains four full runs and four smoke runs, all FINISHED. This read-only command was executed successfully. The working-directory change avoids a Windows path error encountered with an absolute read-only SQLite URI.

```powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
Push-Location 'outputs/colorization/resnet50'
try {
    & $python -B -c "from mlflow import MlflowClient; c=MlflowClient(tracking_uri='sqlite:///file:mlflow.db?mode=ro&uri=true'); e=c.get_experiment_by_name('Rawan_Colorization_ResNet50'); print(e.name,e.experiment_id); [print(r.info.run_name,r.info.status,r.info.run_id) for r in c.search_runs([e.experiment_id])]"
} finally { Pop-Location }
```

## 7. Regression and preservation evidence

Both suites ran under the project interpreter using `python -B -m pytest`, `-q -rs -p no:cacheprovider --tb=short` and new temporary folders. Focused coverage included the CLI, all corrected runners and reporting, legacy RGB and Lab, transfer learning, colorization metrics and Phase 2 benchmark. The root suite targeted `tests/`.

| Environment | Focused | Complete root | Failures |
|---|---|---|---:|
| Stage 4 baseline | 72 passed, 1 skipped | 128 passed, 2 skipped | 0 |
| Stage 5 project venv | 92 passed, 1 skipped | 148 passed, 2 skipped | 0 |
| Stage 5 with isolated scikit-image | 93 passed | 149 passed, 1 skipped | 0 |

The first additional scikit-image run produced 92 passes and **one import failure**. The sandbox could see the top-level namespace but denied access to `skimage.color` under the isolated packages directory. The same command with access to that directory passed the SSIM and Lab checks. No metric code or assertion was relaxed. The remaining optional check requires `pycocoevalcap` for caption scoring. The project venv alone also skips the scikit-image cross-check.

The 20 new cases in `tests/test_colorization_cli.py` cover mock training dispatch, authorization, wrong versions, method mismatches, portable legacy paths, V3 parameters and BatchNorm state, input-derived Lab lightness, RGB validity, explicit splits, output collisions, PSNR labeling and other task dispatch. Existing classification and captioning tests ran without changes. Neither full captioning inference on a real caption checkpoint nor combined two-task evaluation was part of this validation.

### Integrity

Hashes below are SHA-256 of the concatenated lowercase file digest strings in sorted path order. Before and after checks used the same paths and excluded official test data. Groups overlap. Individual controlled checkpoint digests also matched the Stage 4 decision record. The nine notebooks retain all 52 executed code cells and their saved outputs.

| Checked group | Files | Before and after SHA-256 |
|---|---:|---|
| All corrected colorization outputs | 91 | `85bc7be7265bf707c795dac6a3d9a7ffcc94a76d6196e0b98cd9ae355988e201` |
| Corrected full runs, audits and comparison | 47 | `1c5d82144b36ba1844302732d0824f44c20ecf3f5244357508c127779470babe` |
| Corrected notebooks | 9 | `384ab595fd868f78eeebc1e26b1e0e241873ab8ab140e03ced5229fe21e76c37` |
| Stage 4 figures | 8 | `b010472f5ecd52bcf94b58b8d87ffa5a5750f3be3f9fbc316b6f932f8ae3178b` |
| Historical and corrected colorization, other run artifacts, splits and sharing inventories | 221 | `5655cd69ecbd6b85e116536d2746c8a716fa8b30adf24c7a357d82d98565a275` |
| All project notebooks outside notebook caches | 21 | `7f87feb235d559b14f39f8f4fe22de102f086d5726aef4a104e2c1bbfaf5216a` |
| MLflow database and artifact files | 68 | `ffd446c4f2fc47c13996587fd499999ecf0eb037643433353b39ac4ba6e4c441` |

The original manifests describe the training-time source. They remain unchanged. The integrated encoder loader now uses restricted weight loading, so its present source hash differs from the training-time hash. The full model weights and data are unchanged.

## 8. Discussion demonstration

1. Open the saved [comparison notebook](../notebooks/colorization/resnet50/09_rawan_colorization_v1_v2_v3_v4_comparison.ipynb) and state the fixed selection criterion and epoch. No notebook execution is required.
2. Use the following verified command with the saved validation input (`val_1642.png`, local). It creates a new filename and compares its hash with the saved CLI result. It printed `True` in this environment. The model receives normalized replicated grayscale.
3. Show V4’s fresh audit gallery (`diverse_validation_gallery.png`, local), the [benchmark chart](../reports/figures/colorization_resnet50_stage5/colorization_metrics.png) and the saved failure groups. Explain why the external reference uses different training data. Open the read-only MLflow listing above to demonstrate traceability.

```powershell
$out = "outputs/evaluation/rawan_resnet50_stage5"
$encoder = "outputs/runs/transfer_resnet50_finetune_4/encoder_best.pt"
$ck = "outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt"
$png = "$out/demo-$([guid]::NewGuid().ToString('N')).png"
.\.venv\Scripts\python.exe -B -m src.cli predict --task colorization --version v4 --checkpoint $ck --encoder-checkpoint $encoder --device cuda --image "$out/val_1642.png" --output $png
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
Get-Item $png | Select-Object Name,Length
(Get-FileHash $png).Hash -eq (Get-FileHash "$out/v4.png").Hash
```

### Generate and view the saved benchmark section

These exact commands use already computed metrics. The report command generated the numerical section before publication. The checked-in copy also includes attribution and embedded figures. The command refuses to replace an existing file. To demonstrate the results, run just the viewing block.

```powershell
.\.venv\Scripts\python.exe -B -m src.evaluation.phase2_cli report --colorization-dir outputs/evaluation/rawan_resnet50_stage5/benchmark --output reports/colorization_resnet50_validation_benchmark.md
```

```powershell
$out = "outputs/evaluation/rawan_resnet50_stage5"
Import-Csv "$out/benchmark/colorization_results.csv" | Format-Table system,mae,mse,psnr_pooled,psnr,ssim,ab_rmse
Get-ChildItem "$out/benchmark/*.png" | Select-Object Name,Length
```


## 9. Working tree and remaining requirements

### Changes relative to `5f0f9b7`

The original integration included 10 modified files and five new files. Publication adds the verified scikit-image dependency to `requirements.txt` and seven unchanged benchmark figures under `reports/figures/colorization_resnet50_stage5/`. The report includes links and attribution for GitHub review.

| Status | Paths | Purpose |
|---|---|---|
| Modified | `src/cli.py`, `src/evaluation/colorization_inference.py` | Consolidate Rana’s colorization commands, keep the other task handlers, guard full training and protect outputs. |
| Modified | `src/models/checkpoint.py` | Use restricted loading for encoder exports. |
| Added | `src/evaluation/colorization_checkpoint.py` | Share version and provenance checks, RGB/Lab restoration and output validation. |
| Modified | `src/evaluation/colorization_benchmark.py`, `src/evaluation/phase2_report.py` | Use the shared loader, capture baseline samples and checkpoint identity, and distinguish the two PSNR summaries. |
| Modified | `phase2_evaluation_basmala/src/evaluation/phase2_cli.py` | Require an explicit split, preserve repeated labels supplied in separate flags, reject duplicates and protect reports. |
| Added | `src/evaluation/phase2_cli.py` | Expose the existing parser from the project root. |
| Modified | `phase2_evaluation_basmala/scripts/run_phase2_evaluation.ps1`, `phase2_evaluation_basmala/scripts/run_phase2_evaluation.sh` | Require the repository root, a split and a new destination. |
| Modified | `README.md`, `phase2_evaluation_basmala/docs/basmala_evaluation_guide.md` | Update the setup, usage, selected model and validation protocol. |
| Added | `tests/test_colorization_cli.py` | Exercise the integration and guard against regressions. |
| Added | `docs/rawan_resnet50_stage5_integration_results.md`, `reports/colorization_resnet50_validation_benchmark.md` | Record the procedure, evidence, decisions and generated benchmark section. |

Local evidence under `outputs/evaluation/rawan_resnet50_stage5/` includes the validation input, predictions, four audits, benchmark outputs, logs and integration checks (`integration_checks.json`, local). The paths under `outputs/` resolve in this workspace. A fresh clone needs the separate artifacts. The external source, packages and weights in `outputs/evaluation/stage5_dependencies/` stay outside Git. No checkpoint, database, history, notebook or dataset cache was added to Git.

### Required follow-up for final submission

- Obtain approval before the final evaluation. Retain V4 epoch 12. Use the approved official split once, with the same metric definitions and compatible baselines. Keep the official results separate from all validation tables.
- Confirm the team’s captioning CLI, frozen visual encoder, autoregressive decoder, tracking and external benchmark evidence with its owners. Stage 5 verified regression behavior only for the other tasks. Confirm the Milestone 1 grid/random comparison is cited in the team submission.
- Consolidate the final PDF with experimental design, curves, comparisons, model selection, failure examples, limitations and individual contributions. Credit Rana for CLI and optimization, Basmala for evaluation and benchmarking, and Rawan for the controlled colorizers and Stage 5 integration.
- Add the team-approved caption training and prediction commands to the root README. Verify all task commands and environment dependencies on the delivery machine. Prepare the approved Google Drive link to all trained models and verify teammate access. Preserve Git history, review the proposed changes before publication, record the end-to-end video and assemble `TeamXX.zip` for the LMS. The confirmed milestone deadline is December 18 and discussion begins December 19.

### Optional or out of scope

Phase 2 hyperparameter search, Optuna, batch prediction, GUI and extra external colorizers are optional. No additional perceptual experiments or model development are planned. The missing optional caption cross-check does not block colorization validation. There is no unresolved dependency for the local Stage 5 colorization demonstration.
