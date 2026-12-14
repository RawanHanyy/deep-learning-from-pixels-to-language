# Rawan — V3 encoder fine-tuning experiment

## Objective
Test whether adapting the Phase-1 ResNet18 encoder improves grayscale-to-RGB colorization. This is a *controlled experiment*, not a guaranteed fix for muted colors.

## Safe installation
Extract the ZIP into your repository root, merging `src/`, `tests/`, `notebooks/`, `docs/`. **Only NEW files are included.** Existing V1, V2 and teammate files are unchanged. Be on `feature/rawan-colorization-improvement`.

## Files
- `src/training/colorization_v3.py`: new training routine with two LR parameter groups and V1 loss.
- `tests/test_colorization_v3.py`: eight fast tests; no dataset downloads.
- `notebooks/colorization/04_rawan_colorization_v3.ipynb`: guided smoke test, then opt-in full training.

## Step 1: tests
From the repo root, while `.venv` is active:
```powershell
python -m pytest tests/test_colorization.py tests/test_colorization_v3.py -q
```
Expect **9 passed** (1 existing + 8 new).

## Step 2: smoke test
Open `notebooks/colorization/04_rawan_colorization_v3.ipynb` in VS Code, choose `.venv` kernel, run sections 1–5. Uses 1 epoch, 32 train + 8 validation images (debug subset), batch 4. Output: `outputs/colorization/transfer18_unfrozen_v3_smoke/best.pt`. If you get CUDA out-of-memory, restart kernel and use `batch_size=2`. The smoke metrics are **not** comparable with full V1.

## Step 3: full experiment (only after successful smoke)
In section 6, set `RUN_FULL=True`; run that cell. Uses all 5,194 train / 800 validation images, 15 epochs, fresh Phase-1 ResNet18 weights, same V1 RGB loss, trainable encoder LR=1e-5 and decoder LR=1e-3. The output directory is `outputs/colorization/transfer18_unfrozen_v3_full/`.

**Control:** V1's decoder was trained with a frozen encoder. V3 starts a newly initialized decoder, so differences due to training stochasticity remain; this experiment isolates the encoder training strategy at the architectural level, but isn't a strict one-variable ablation against a run of V1 with identical initialization and optimizer settings. Prefer a repeated-seed comparison before generalizing.

## Step 4: validation comparison
Run `02_rawan_colorization_quality_audit.ipynb` with V3 `best.pt`, saving to a new `audit_v3` directory. Compare V1's 0.03733 validation MAE, pooled 23.46 dB PSNR, full validation gallery and color statistics. **Do not pick the final model based on official CUB test-set scores.**

## Team compatibility
The trained V3 checkpoint uses the same `model_state`, `frozen`, `decoder_width`, `size`, `normalization` fields as V1. The existing checkpoint-loading approach can reconstruct V3 by using its saved `frozen=False`. Rana's CLI should choose a checkpoint path rather than hard-code V1, and Basmala can run evaluation on V1 now. Save V3 outputs separately; do not push `.pt` files to Git.

## Safety checklist
- No V1 or V2 scripts changed.
- No current team CLI files changed.
- No official test dataset used during training or selection.
- Full training never starts automatically when the notebook is Run All with default `RUN_FULL=False`.
