# Discussion guide for Rana and Basmala

Rawan migrated colorization to the Phase 1 ResNet50 encoder, integrated the corrected checkpoints and consolidated duplicate evaluation files. The [Stage 5 record](rawan_resnet50_stage5_integration_results.md) gives exact reproduction commands and the [benchmark report](../reports/colorization_resnet50_validation_benchmark.md) includes the seven saved figures. All scores below are validation results.

## Rana · CLI and optimization

### Your original contribution

You provided the shared task CLI and classification search workflow. The project still dispatches training and prediction through `src.cli`. Classification grid and random search remain available. Section 5.8 makes Phase 2 tuning optional.

### What the encoder correction required

Rawan integrated the four corrected recipes in `src/cli.py`. The training handler `_colorization_train` routes V1 to `run_v1` and V2–V4 to `run`. The prediction and audit handlers `_colorization_predict` and `_colorization_evaluate` use the same version and encoder checks. The new encoder has different feature widths. A full model must be restored with its matching architecture, normalization, manifest and encoder.

In `src/evaluation/colorization_checkpoint.py`, `repo_path`, `_encoder_path`, `checkpoint_version`, `load_colorizer` and `validate_rgb` handle portable paths, metadata, strict state loading and RGB validation. V3 restores learned parameters and BatchNorm buffers. In `src/evaluation/colorization_inference.py`, `predict_colorization_image` uses this loader and refuses image overwrites. In `src/models/checkpoint.py`, `load_encoder` uses restricted deserialization.

### Earlier issues fixed in Stage 5

The later training and evaluation definitions shadowed earlier handlers. Duplicate `TASKS` registrations hid routes and the active paths assumed V4. Rawan consolidated them and updated `build_parser` and `_dispatch` for version checks, full-training authorization and clear errors. Validation audits require an explicit validation split. Invalid legacy configuration examples are now archived.

### Organization and preserved behavior

Cleanup made no changes to your CLI, `_cls_search`, `src/training/search.py`, search spaces, classifier, caption handlers or optimizer logic. Legacy ResNet18 checkpoint loading remains covered. No tuning study was launched.

### Verified discussion commands

Run from the repository root with the project environment activated. The first command was exercised in dry-run mode. The Stage 5 prediction used the local image exported from validation index 1642 and a unique destination.

```powershell
python -B -m src.cli train --task colorization --version v4 --config configs/colorization_resnet50_v4.yaml --mode full --allow-full --dry-run
$out = "outputs/evaluation/rawan_resnet50_stage5"
$encoder = "outputs/runs/transfer_resnet50_finetune_4/encoder_best.pt"
$ck = "outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt"
$png = "$out/demo-$([guid]::NewGuid().ToString('N')).png"
.\.venv\Scripts\python.exe -B -m src.cli predict --task colorization --version v4 --checkpoint $ck --encoder-checkpoint $encoder --device cuda --image "$out/val_1642.png" --output $png
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
Get-Item $png | Select-Object Name,Length
(Get-FileHash $png).Hash -eq (Get-FileHash "$out/v4.png").Hash
```

Keep the dry-run flag. No training is needed to show the [executed comparison](../notebooks/colorization/resnet50/09_rawan_colorization_v1_v2_v3_v4_comparison.ipynb).

### Limits to explain

The CLI can enforce checkpoint compatibility but cannot infer the original color from grayscale with certainty. V4 often misses vivid plumage. Classification data construction loads the official split even when scoring validation, so defer those commands. A real caption run still needs the team’s checkpoint, vocabulary, encoder and configuration.

## Basmala · evaluation and benchmarking

### Your original contribution

You supplied the caption and colorization metrics, baseline adapters, bootstrap comparisons, gallery selection, scoring and reporting workflows. Your parser and handlers are the active implementation.

### What the encoder correction required

V1–V3 produce RGB. V4 produces two Lab chroma channels. Its RGB adapter reconstructs lightness solely from the grayscale input. This head difference also existed for historical V4. Strict RGB-only loading would fail regardless of backbone. The corrected model loader additionally verifies ResNet50 provenance and retains V3’s updated encoder.

### Earlier issues fixed in Stage 5

- In `src/evaluation/colorization_benchmark.py`, `load_model_checkpoint` stopped retrying unrestricted loading. `make_model_predictor` and `evaluate_systems` require finite RGB within [0,1]. `fit_chroma_baselines` and `run_colorization_benchmark` record training IDs, seed and run identity. `_to_numpy_batches` reports progress.
- `write_tables` preserves more precision. `plot_metric_bars`, `plot_training_curves` and `src/evaluation/phase2_report.py::colorization_section` distinguish overall MSE converted to dB from the average of individual image dB values.
- In the original nested `phase2_cli.py`, `build_parser`, `_pairs` and `run_report` addressed implicit split selection, lost repeated arguments, duplicate labels and report collisions. The combined scripts gained explicit split, project-root and destination checks. The missing root entry point initially forwarded to the nested parser.

### Repository organization

The following paths are relative to `phase2_evaluation_basmala/` on the left. Rawan transferred the parser and handlers unchanged into the root implementation. The nested CLI delegates back to the root. Run commands from the project root.

| Former path | Current ownership in the repository |
|---|---|
| `reports/basmala_evaluation_template.md` | [Root copy](../reports/basmala_evaluation_template.md) |
| `src/evaluation/caption_benchmark.py` | [Root copy](../src/evaluation/caption_benchmark.py) |
| `src/evaluation/caption_metrics.py` | [Root copy](../src/evaluation/caption_metrics.py) |
| `src/evaluation/caption_open_baselines.py` | [Root copy](../src/evaluation/caption_open_baselines.py) |
| `src/evaluation/caption_runtime.py` | [Root copy](../src/evaluation/caption_runtime.py) |
| `src/evaluation/colorization_benchmark.py` | [Root copy](../src/evaluation/colorization_benchmark.py) with Stage 5 fixes |
| `src/evaluation/colorization_metrics.py` | [Root copy](../src/evaluation/colorization_metrics.py) |
| `src/evaluation/colorization_open_baselines.py` | [Root copy](../src/evaluation/colorization_open_baselines.py) |
| `src/evaluation/phase2_report.py` | [Root copy](../src/evaluation/phase2_report.py) with Stage 5 fixes |
| `tests/test_caption_metrics.py` | [Root copy](../tests/test_caption_metrics.py) |
| `tests/test_colorization_metrics.py` | [Root copy](../tests/test_colorization_metrics.py) |
| `tests/test_phase2_benchmark.py` | [Root copy](../tests/test_phase2_benchmark.py) |
| `src/evaluation/phase2_cli.py` | [Canonical parser and handlers](../src/evaluation/phase2_cli.py) plus legacy wrapper |
| `reports/phase2_evaluation_section.md` | Both heading-only placeholders retired. Generate a fresh report or use the saved benchmark. |

### Preserved behavior and measured results

Caption scoring, BLEU, ROUGE-L, CIDEr-D, RGB and Lab metrics, SSIM, bootstrap logic and gallery ranking are unchanged. Both local chroma baselines used the same 400 training IDs, seed 42. The external ECCV16 model received the same 800 validation images with its own internal preprocessing.

| System | RGB MAE | Pooled PSNR (dB) | SSIM |
|---|---:|---:|---:|
| V1 | 0.03651522 | 23.6476 | 0.93019 |
| V2 | 0.03639142 | 23.6012 | 0.92984 |
| V3 | 0.03774984 | 23.4834 | 0.92374 |
| V4, epoch 12 | 0.03421145 | 23.8877 | 0.94589 |
| Replicated grayscale | 0.04278351 | 21.8492 | 0.94223 |
| Mean ab | 0.04554440 | 22.1645 | 0.94162 |
| ab by lightness | 0.04249197 | 22.2726 | 0.93748 |
| Zhang ECCV16 | 0.06574494 | 20.3017 | 0.91384 |

The following help commands were checked. The report handler also regenerated the same Markdown from saved metrics in a temporary directory before and after consolidation.

```powershell
python -B -m src.evaluation.phase2_cli colorization --help
python -B -m src.evaluation.phase2_cli caption --help
python -B -m src.evaluation.phase2_cli report --help
python -B -m phase2_evaluation_basmala.src.evaluation.phase2_cli colorization --help
```

### Limits to explain

V4’s mean image PSNR was 25.8725 dB while pooled PSNR was 23.8877 dB. Use the pooled value for the controlled comparison. ECCV16 used different training data. These validation scores cannot establish human preference. The optional caption metric cross-check requires `pycocoevalcap`. Full caption inference and the combined launchers still need confirmation with a real caption run.
