# Rawan's Phase 2 colorization starter

These files are additions to `deep-learning-from-pixels-to-language`; merge them into the existing repository **without deleting other folders or replacing the main README**.

## Files to add

- `notebooks/colorization/01_rawan_colorization.ipynb`: step-by-step experimental notebook
- `src/data/colorization.py`: paired grayscale + RGB data; uses Phase 1 split JSON
- `src/models/colorization.py`: skip-connected decoder reusing saved Phase 1 visual encoder
- `src/training/colorization.py`: baseline training, validation and checkpoint saving
- `src/visualization/colorization.py`: qualitative comparison figures
- `configs/colorization_baseline.yaml`: configuration reference (not yet wired into shared CLI)
- `tests/test_colorization.py`: synthetic smoke test

## Start

1. `git switch main` then `git pull origin main`, and `git switch -c feature/rawan-colorization`.
2. Copy folder contents from this archive into repository root, keeping paths unchanged.
3. Activate your normal Python 3.12 environment and install repository dependencies. Do not blindly replace your working PyTorch/CUDA setup.
4. From repository root, run `python -m pytest tests/test_colorization.py -q`.
5. Open `notebooks/colorization/01_rawan_colorization.ipynb` in VS Code, choose correct kernel, and run cells top-down.
6. Set `ENCODER_CHECKPOINT` to an **exported** Phase 1 encoder checkpoint. The current GitHub source code does not include trained model weights. If only `best.pt` exists, use optional export cell, with the original training normalization mean/std.
7. First run with `EPOCHS=1`, `DEBUG_SUBSET=64`. Then switch to full data (`DEBUG_SUBSET=None`) and more epochs.
8. Training creates `outputs/colorization/rawan_baseline/best.pt`, `history.csv`, and visualizations; keep weights outside Git.

## Caveats and responsibilities

- The base model starts with an **RGB-trained Phase 1 encoder**: grayscale luminance is repeated across 3 channels and normalized with the actual checkpoint's RGB mean/std. This keeps original convolution weights and uses image representations learned in Phase 1.
- The encoder is frozen initially; compare partial fine-tuning later if the baseline struggles.
- Do not create a new random test split or tune on the official test set. Data indices come from `outputs/splits/split_seed42_val0.15.json` (training/validation).
- Pixel MAE and PSNR are correctly computed in `[0,1]` with peak value 1, but perceptual quality should also be judged by qualitative bird images and failure cases.
- On colorization, do not apply random color jitter to targets; flipping RGB **before** converting to gray keeps input/target perfectly aligned.
- This package is a tested starter, **not a claimed trained model or final evaluation**. Only the synthetic forward smoke test was run. Full Hugging Face training requires network, compute, and a real encoder checkpoint.
- Rana owns common CLI integration and Optuna colorization tuning. Basmalah owns test evaluation and benchmarking. Keep interfaces stable when coordinating with them.
