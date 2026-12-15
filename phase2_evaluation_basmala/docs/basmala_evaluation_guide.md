# Phase 2 - Evaluation and benchmarking (Basmala)

Everything here is **additive**: new files only, no existing file is edited.
Copy the folders into the repository root keeping the paths.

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

## What I need from teammates

| From | Needed | Used for |
|---|---|---|
| **Mariam** | caption run folder(s) with `best.pt`, `config.yaml`, `vocab.json`; ideally `predictions_test.json` (else the script generates it with her `caption_test.export_test_predictions`). One folder for the baseline run and one for the **Optuna-best** run | caption results, baseline-vs-tuned comparison |
| **Mariam** | the Optuna study file (CSV/db) | cite the search in the report (not needed by the code) |
| **Rawan** | every colorization `best.pt` (V1..V4) + each `history.csv` | colorization results, training curves |
| **Rawan** | the Phase 1 encoder file the checkpoints point to (`encoder_checkpoint` inside the .pt) | rebuilding the models |
| **Rana** | Optuna-tuned colorization `best.pt` (same format) | include it as another `--model` |
| **Rana** | register the two evaluate handlers (below), add `scikit-image` only if the Zhang baseline is used | CLI integration |

The colorization loader needs checkpoints written by Rawan's trainers (keys
`model_state, encoder_checkpoint, frozen, decoder_width, size, normalization`). A V4 trainer that keeps
those keys works unchanged; if a key is missing the error names it.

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

## Run it (Windows PowerShell, repo root, venv active)

```powershell
# captioning: baseline run vs Optuna-tuned run
python -m src.evaluation.phase2_cli caption --run baseline=outputs/runs/<caption_baseline> tuned=outputs/runs/<caption_optuna_best> --split test --with-retrieval --gallery --output outputs/evaluation/caption

# colorization: all versions + baselines (add --zhang-repo C:\path\to\colorization for the open-source reference)
python -m src.evaluation.phase2_cli colorization --model V1=outputs/colorization/<v1>/best.pt V3=outputs/colorization/<v3>/best.pt V4=outputs/colorization/<v4>/best.pt --history V1=outputs/colorization/<v1>/history.csv V3=outputs/colorization/<v3>/history.csv V4=outputs/colorization/<v4>/history.csv --split test --output outputs/evaluation/colorization

# report section with tables filled from the results
python -m src.evaluation.phase2_cli report --caption-dir outputs/evaluation/caption --colorization-dir outputs/evaluation/colorization --output reports/phase2_evaluation_section.md
```

Quick check before the real run: `--split val --subset 64` (colorization) and `python -m pytest tests -q`.

## Hook for Rana (`src/cli.py`)

```python
def _cap_evaluate(args):
    from src.evaluation.phase2_cli import evaluate_caption_cli
    evaluate_caption_cli(args)

def _color_evaluate(args):
    from src.evaluation.phase2_cli import evaluate_colorization_cli
    evaluate_colorization_cli(args)

TASKS["caption"] = {**TASKS.get("caption", {}), "evaluate": _cap_evaluate}
TASKS["colorization"] = {**TASKS.get("colorization", {}), "evaluate": _color_evaluate}
```

Then `python -m src.cli evaluate --task caption --checkpoint outputs/runs/<run>/best.pt --split test` and
`python -m src.cli evaluate --task colorization --checkpoint outputs/colorization/<run>/best.pt --split test` work.

## Limits you should know

* Not run on real checkpoints: this package was developed without the trained weights, the CUB download or a GPU.
  The metric code is verified against `pycocoevalcap` and scikit-image; the drivers are tested on synthetic data.
  The torch glue (`load_model_checkpoint`, `caption_runtime`) mirrors Rawan's and Mariam's own loading code but
  has to be run once on your machine.
* METEOR and SPICE need Java and are not included. CIDEr-D is printed raw and x100.
* The attribute scores use a hand-written colour / body-part word list (in `caption_metrics.py`); they are a
  diagnostic, not a standard metric.
* PSNR/SSIM/MAE reward blurry, desaturated outputs; read them with ab-RMSE, the colourfulness gap and the galleries.
