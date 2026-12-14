# Image Colorization — Milestone 2 (Rawan)

> Contribution for the team final report. Results reported in this section are from the held-out 800-image **validation** split, not the official test split. The four archived training histories were imported into MLflow retrospectively. Adjust section numbering when integrating into the final report.

## Task, dataset, and preprocessing

We trained an image-to-image model to reconstruct the color of bird photographs from grayscale input. We used CUB-200-2011 and the existing shared Phase 1 split: 5,194 images for training and 800 held out for validation. Every color target was obtained from the original RGB image; its grayscale input was generated from the same, identically resized and augmented RGB image. The official CUB test partition was reserved for final evaluation. Inputs were 224×224, with grayscale replicated to three channels and normalized using metadata stored in the reused encoder checkpoint. Target RGB values were in [0,1]. Training augmentation used paired horizontal flips.

## Architecture and transfer of learning

All versions reused the Phase 1 fine-tuned ResNet18 encoder in an image-to-image architecture with a U-Net-style decoder. Intermediate spatial feature maps were concatenated into the decoder through skip connections. The decoder progressively upsamples features to image resolution. The baseline decoder predicted RGB through a three-channel sigmoid output. The V4 decoder predicted two normalized CIELAB chroma channels (a,b) through a tanh output. The luminance used to reconstruct V4's RGB output was derived **only from the grayscale input**, never from the target image. This avoids target leakage. V1, V2 and V4 kept the encoder frozen; V3 fine-tuned it with a smaller learning rate than the decoder. Encoder unfreezing is permitted for colorization under Section 6.2.1; the explicit encoder-freezing requirement in Section 6.2.2 refers to captioning.

## Experiments and quantitative results

| Version | Experiment | Encoder | Objective / change | Best validation RGB MAE ↓ | Pooled PSNR ↑ |
|---|---|---|---|---:|---:|
| V1 | RGB baseline | Frozen | L1 + 0.2 MSE | 0.03733 | 23.46 dB |
| V2 | RGB chroma-aware loss | Frozen | Added RGB channel-difference chroma penalty (weight 0.3) | 0.03761 | 23.33 dB |
| V3 | Encoder unfreezing | Trainable | V1 loss; encoder LR 1e-5, decoder LR 1e-3 | 0.03792 | 23.42 dB |
| V4 | Lab chroma prediction | Frozen | Normalized ab L1 + 0.2 RGB L1 | **0.03449** | **23.81 dB** |

All full experiments were trained for 15 epochs. Best checkpoints were selected by the same held-out validation RGB MAE criterion. Checkpoint-selection epochs were V1 epoch 11, V2 epoch 15, V3 epoch 13, and V4 epoch 14.

## Final validation-based model selection

V4 achieved the best validation RGB MAE and PSNR of the four experiments. Its MAE improved by approximately **7.6%** relative to V1, and it had lower per-image MAE than V1 for **612 of the same 800 validation images**. It also improved over an untrained grayscale-repetition baseline in 570 of the 800 images. This supports choosing V4 for final integration and one-time official test-set evaluation. The four-way comparison used identical validation image indices and ground-truth RGB targets. The selected model was not chosen using the official test set.

## Failure analysis and limitations

Pixel-level accuracy does not guarantee perceptually accurate colorization. Original color information is ambiguous after grayscale conversion, and a regression objective may favor common or muted hues. V1 often underpredicted vivid bird colors. V2's added chroma penalty did not meaningfully improve RGB reconstruction; V3's unfrozen encoder also failed to improve validation MAE. V4 improved pixel metrics but still produced muted or incorrect colors for some vividly colored birds. Whole-image metrics may be dominated by backgrounds, so representative same-image galleries are essential. The RGB channel-range proxy is **not** a perceptual saturation or color-accuracy metric. Do not claim that V4 fully solved vivid-color reconstruction.

## Reproducibility, tracking, and implementation

Training and evaluation are implemented in Python modules under `src/`, not exclusively in notebooks. Version-specific experiment notebooks and full validation audits are under `notebooks/colorization/`. Notebook 09 makes the final version comparison. Each trained run saved `history.csv` and `best.pt`; validation audits saved per-image CSV, summary JSON, and galleries. The four saved histories were **retrospectively imported into MLflow** using `scripts/backfill_colorization_mlflow.py`. These are historical imports, **not live-logged experiments**. The MLflow local SQLite database is not committed to GitHub. The final checkpoint is `outputs/colorization/transfer18_lab_v4_full/best.pt`; its loader needs the Phase 1 encoder checkpoint `outputs/runs/transfer_resnet18_finetune/encoder_best.pt`. V4's internal ab output must be converted into RGB using its compatibility adapter for external inference.

## Figures and evidence (repository paths)

- **Figure 1 — Validation RGB MAE versus epoch:** `reports/figures/colorization/01_validation_mae_curves.png`. MAE is mean absolute difference between RGB prediction and ground truth; lower is better.
- **Figure 2 — Validation PSNR versus epoch:** `reports/figures/colorization/02_validation_psnr_curves.png`. PSNR is derived from RGB MSE with unit peak intensity; higher is better.
- **Figure 3 — Training RGB MAE versus epoch:** `reports/figures/colorization/03_training_rgb_mae_curves.png`. Use the comparable RGB MAE, not the raw training objectives, because V4 uses a different loss.
- **Figure 4 — Four-version metric comparison:** `reports/figures/colorization/04_final_model_comparison.png`.
- **Visual evidence to supply from local audit outputs:** `outputs/colorization/comparison_v1_v4/same_images_v1_v2_v3_v4.png`. This compares the same birds across models, grayscale inputs and original RGB targets. This output is not committed to GitHub.
- **Architecture illustration to add if available:** frozen Phase 1 ResNet18 → U-Net-style upsampling decoder and skip concatenations → predicted Lab `a,b` → combine with grayscale-derived `L` → RGB. Do not claim a formal diagram exists unless attached.

These figure PNGs were reconstructed from the saved experiment histories, not exported directly from the MLflow UI. For the report's tracking evidence, additionally capture the actual local MLflow runs screen showing the four retrospectively imported runs.

## Remaining team-level verification (do not present as completed)

- Verify CLI **training and prediction** for colorization (the current `src/cli.py` did not yet register the task when checked).
- Verify final official-test metrics on the **locked** V4 checkpoint, without further selection/tuning on test results.
- Add an external benchmark using a published or open-source result with compatible dataset, split, and metrics, or explicitly discuss why comparison is limited.
- Provide the trained checkpoint files via Google Drive, exact README commands, complete final report PDF, and demo video.
- Add experiment tracking evidence and identify team member contributions.

## Individual contribution attribution

Rawan developed the colorization architecture and four controlled V1–V4 experiments, ran full validation audits, compared models on an identical validation split, selected the V4 Lab checkpoint, and prepared the archived-histories MLflow import and visual evidence. Team-level CLI integration, final test evaluation and external benchmarking require confirmation from their assigned owners before the final report is submitted.
