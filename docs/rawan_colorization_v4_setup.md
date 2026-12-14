# V4 — Lab ab regression (controlled experiment)

**Goal:** investigate dull bird colors without modifying V1–V3.

## What changed?
- Reuse frozen fine-tuned Phase-1 ResNet18, the existing data split and U-Net-style decoder feature topology.
- Change decoder output from 3-channel RGB to **two normalized CIELAB `a,b` channels**.
- Compute `L` only from the actual grayscale input. **Never** use ground-truth RGB `L` during reconstruction.
- Convert predicted Lab back to RGB for fair whole-image MAE and pooled PSNR comparisons.
- Training objective: normalized ab L1 plus 0.2 times RGB L1; checkpoint selected by RGB validation MAE.
- This change may still predict muted colors. It is a hypothesis, not guaranteed improvement.

## Files
- `src/models/colorization_lab.py`: Lab conversion, architecture, checkpoint loading.
- `src/training/colorization_v4.py`: training, losses, histories, best checkpoint.
- `src/evaluation/colorization_v4_audit.py`: same 800-image evaluation and gallery format as V1–V3.
- `tests/test_colorization_v4.py`: 7 synthetic tests, no dataset download.
- `notebooks/colorization/07_rawan_colorization_v4.ipynb`: smoke test, opt-in full training.
- `notebooks/colorization/08_rawan_colorization_v4_quality_audit.ipynb`: V4 validation audit.

## Steps
1. Merge archive folders into repository on a **new improvement branch** (not main).
2. `python -m pytest tests/test_colorization_v4.py -q`
3. Open notebook 07 and run its setup and smoke-test cells.
4. Full training only after smoke test passes; set `RUN_FULL = True` in the final section (15 epochs, batch size 4, `subset=None`).
5. Run notebook 08 only after full training to evaluate the selected best checkpoint.
6. Keep V1 stable for teammates; do not merge until code review and visual comparison.

## Cautions
- The model accepts ImageNet-normalized **replicated grayscale** input, like V1.
- Encoder checkpoint and shared `split_seed42_val0.15.json` are required locally.
- V4 checkpoint contains a two-channel decoder and cannot load in V1–V3's three-channel checkpoint loader. Use `load_lab_checkpoint` and the adapter in the V4 audit.
- Use validation for development and choose final model before evaluating untouched official test data.
- `RGBAdapter` is the compatibility interface for inference/evaluation: standardized input `B,3,H,W`, output RGB `[0,1]`.
