# Colorization V1 validation audit

Copy all files to the **repository root**, preserving paths. Open `notebooks/colorization/02_rawan_colorization_quality_audit.ipynb`. It requires the existing Phase 1 encoder and your V1 `best.pt` checkpoint. Run cells in order in the same `.venv` as your existing notebook. The module intentionally avoids `src/cli.py` (Rana owns CLI integration).

Results are saved under `outputs/colorization/transfer18_finetune_rawan_full_v1/audit_v1/`:
- `validation_summary.json`: validation aggregate metrics
- `validation_per_image.csv`: per-image MAE, MSE, PSNR and channel range
- `diverse_validation_gallery.png`: 12 class-spread + 4 colorful + 4 worst MAE examples
- `gallery_selection.json`: explicit reproducible image IDs and selection groups
- `error_and_color_analysis.png`: model-vs-grayscale MAE, predicted-vs-target channel range

Expected dataset: 5,994 original CUB_train images; saved validation split of 800 images. Official CUB_test not loaded. Run `git status` to verify generated `outputs/` artifacts are not unintentionally staged.

**Caution:** original best checkpoint was selected using validation. Repeatedly choosing models on validation can cause selection bias. Treat this as diagnostic work, and reserve test data for one final evaluation.
