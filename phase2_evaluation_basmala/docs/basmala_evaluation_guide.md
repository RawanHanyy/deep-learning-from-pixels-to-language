# Phase 2 - Evaluation and benchmarking (Basmala)

This is Basmala’s original evaluation toolkit. The main repository now exposes its parser and maintains the integrated evaluators under the root `src/evaluation/`. Keep the root compatibility changes when updating the toolkit.

## What is in the package

| File | Purpose |
|---|---|
| `src/evaluation/caption_metrics.py` | BLEU-1..4, ROUGE-L, CIDEr-D (match `pycocoevalcap` to 1e-6), diversity stats, colour / colour+part attribute scores, paired bootstrap |
| `src/evaluation/caption_benchmark.py` | scores caption runs and baselines on identical images, failure cases, plots |
| `src/evaluation/caption_runtime.py` | the torch/HF parts: encoder features and training captions (for the retrieval baseline) |
| `src/evaluation/caption_open_baselines.py` | optional zero-shot BLIP reference |
| `src/evaluation/colorization_metrics.py` | MAE, MSE, PSNR, SSIM (match scikit-image), CIELab ab-RMSE / Delta-E, colourfulness, non-learned baselines |
| `src/evaluation/colorization_benchmark.py` | evaluates any number of colorization checkpoints (V1, V2, V3, V4, Optuna-tuned ...) against baselines, galleries, training curves |
| `src/evaluation/colorization_open_baselines.py` | optional Zhang et al. ECCV16 / SIGGRAPH17 reference |
| `src/evaluation/phase2_cli.py` | `caption`, `colorization`, `report` commands + adapters for `src/cli.py` |
| `src/evaluation/phase2_report.py` | builds the report section from the saved JSON (no hand-typed numbers) |
| `tests/test_*.py` | 21 tests, all synthetic, no downloads |
| `scripts/run_phase2_evaluation.ps1 / .sh` | one-shot run |

## Original team handoff

Phase 2 tuning is optional under section 5.8. Tuned rows below apply only when such a study exists. The controlled colorization runs are complete without a tuning study.

| From | Needed | Used for |
|---|---|---|
| **Mariam** | caption run folder(s) with `best.pt`, `config.yaml`, `vocab.json`; ideally `predictions_test.json` (else the script generates it with her `caption_test.export_test_predictions`). One folder for the baseline run and one for the **Optuna-best** run | caption results, baseline-vs-tuned comparison |
| **Mariam** | the Optuna study file (CSV/db) | cite the search in the report (not needed by the code) |
| **Rawan** | every colorization `best.pt` (V1..V4) + each `history.csv` | colorization results, training curves |
| **Rawan** | the Phase 1 encoder file the checkpoints point to (`encoder_checkpoint` inside the .pt) | rebuilding the models |
| **Rana** | Optuna-tuned colorization `best.pt` (same format) | include it as another `--model` |
| **Rana** | register the two evaluate handlers (below), add `scikit-image` only if the Zhang baseline is used | CLI integration |

The colorization loader needs checkpoints written by Rawan's trainers (keys
`model_state, encoder_checkpoint, frozen, decoder_width, size, normalization`). V4 requires a two-channel Lab head and RGB reconstruction. The integrated loader also validates the method and provenance.

## Fair-comparison protocol (what the report should say)

1. One split: models are selected on validation; the **official test split is evaluated once** for the final table
   (`--split test`). Use `--split val` for dry runs.
2. Every system sees identical images, identical grey inputs (BT.601 luma, 224 px padded) and identical
   references; the code refuses to compare runs that cover different images or use different normalisation.
3. Baselines use training data only (generic caption, nearest training image, mean/lightness colour).
4. Confidence: 95 % paired bootstrap intervals; "clear difference" means the interval excludes 0.
5. Open-source / published references are context, not equal-data comparisons: BLIP and Zhang et al.
   are trained on far more data; published CUB captioning numbers (Chen et al., ICCV 2017) use another split and
   pipeline. The report text says so.
6. Padding pixels count in every colorization metric for every system (same bias for all).

## Running the integrated version

Run from the main repository root with the project environment active. Rana’s `src.cli` handles single-image prediction and validation audits. Basmala’s Phase 2 parser is reused by the root `src.evaluation.phase2_cli` module. It imports the root evaluation code, including the verified RGB and Lab adapter. Use the [Stage 5 commands and measured results](../../docs/rawan_resnet50_stage5_integration_results.md) for the four completed models, their histories and the external ECCV16 reference.

- `python -m src.evaluation.phase2_cli colorization --help` lists the model, history, reference and external baseline options.
- `python -m src.evaluation.phase2_cli caption --help` lists the existing caption options. Validation can use an existing run’s `predictions_val.json`.
- `python -m src.evaluation.phase2_cli report --help` describes the report inputs. Use a fresh output file.

The benchmark requires an explicit split. For development use `--split val` and a fresh output directory. The combined PowerShell and Bash launchers also require a split and output destination. They run captioning as well, so prefer the individual command for colorization work. Leave official evaluation for the approved final stage.

The locked V4 checkpoint uses normalized Lab ab with input-derived lightness. RGB versions return three channels directly. The benchmark scores all systems in RGB and reports pooled and mean per-image PSNR separately. Its two fitted chroma baselines record the seed and sampled training IDs in `baseline_training.json`.

## Limits you should know

* The original toolkit was developed with synthetic data. Stage 5 exercises the root colorization path on real validation images. Captioning evaluation remains separate.
* METEOR and SPICE need Java and are not included. CIDEr-D is printed raw and x100.
* The attribute scores use a hand-written colour / body-part word list (in `caption_metrics.py`); they are a
  diagnostic, not a standard metric.
* PSNR/SSIM/MAE reward blurry, desaturated outputs; read them with ab-RMSE, the colourfulness gap and the galleries.
