# Basmala - the remaining evaluation items

This package adds the tools that were missing for Phase 2 evaluation. It reuses the existing
`src/evaluation/caption_benchmark.py`, `caption_metrics.py`, `caption_open_baselines.py` and `phase2_cli.py`.

| Missing item | Where it is covered |
|---|---|
| Actual captioning evaluation results | `python scripts/run_basmala_missing.py ...` (validation + official test, BLEU-1..4, ROUGE-L, CIDEr-D, bootstrap CIs) |
| Generated vs reference captions | `src/evaluation/caption_examples.py` -> `generated_vs_reference.{md,csv,json,png}` |
| Captioning failure analysis | `caption_failures.json` + automatic reason counts in the report section |
| External captioning benchmark | nearest-training-image baseline, generic-caption baseline, zero-shot BLIP (`--with-blip`), published CUB numbers (Chen et al. 2017) as context |
| External classification benchmark | `src/evaluation/classification_external_benchmark.py` |

## Prerequisites

* Mariam's finished run folder (contains `best.pt`, vocabulary and config).
* Internet for the first test run (Hugging Face `Multimodal-Fatima/CUB_test`, BLIP weights).
* `pip install -r requirements.txt -r requirements_basmala_missing.txt`

## Run

```bash
# 1. check inputs only
python scripts/run_basmala_missing.py --caption-run-dir outputs/runs/<run> --dry-run

# 2. everything (GPU recommended; use --device cpu otherwise)
python scripts/run_basmala_missing.py --caption-run-dir outputs/runs/<run> --device cuda \
    --published-json configs/published_cub_classification.json
```

Results land in `outputs/evaluation/` (`caption_val/`, `caption_test/`, `caption_examples/`,
`classification_external/`) and the report section in `reports/basmala_missing_evaluation_<timestamp>.md`.

Options: `--skip-blip` (no internet / no `transformers`), `--skip-retrieval`, `--skip-val`, `--skip-test`,
`--force-test` (the official test split is evaluated once by default; existing results are not overwritten).

## Protocol (state this in the report)

1. Model selection was done on validation; the official test split is evaluated once.
2. Every system sees the same images and references; the code refuses unequal image sets.
3. Baselines use training data only.
4. BLIP and published numbers are context, not equal-data comparisons.

## Classification references

`configs/published_cub_classification.json` holds two published CUB-200-2011 results. They were entered from the
papers and are marked `"verified": false`; open each paper, confirm the number, then set `"verified": true`
before the final PDF. The comparison is explicitly *not* like-for-like (448 px, specialised architectures vs
our 224 px ResNet50 fine-tune).

## Tests

`python -m pytest tests/test_basmala_missing.py` (synthetic data, no downloads).

## Training + evaluation in one run

`python scripts/run_caption_pipeline.py --encoder <encoder_best.pt>` trains the caption decoder with the existing
`configs/caption_baseline.yaml`, writes curves and a run summary, verifies `src.cli predict --task caption` on a real test
image, runs the evaluation above and zips everything into `outputs/caption_deliverables.zip`.
Colab version: `notebooks/captioning/run_caption_pipeline_colab.ipynb`.
