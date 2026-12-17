# ResNet50 colorization handoff for Rana and Basmala

16 December 2026 • Rawan • Validation only

**Selected model** — V4, epoch 12, `outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt`. SHA-256 `8004025297adbc89379098470b055d070e73422182ff6a94da74c0bd68fe2200`. The validation decision (local `outputs/colorization/resnet50/comparison/r50-20261216-01/validation_model_selection.json`) records all four hashes. Keep this controlled comparison separate from tuning. The official test set remains unused.

## Local artifacts

Resolve paths from the repository root. The checkpoints are local files outside Git. Each sibling `audit_vN/` contains the 800 validation rows, summary, gallery selection and diagnostics. Preserve these directories.

| Version | Checkpoint | History | Manifest |
|---|---|---|---|
| V1 | local `outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/best.pt` | local `outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/history.csv` | local `outputs/colorization/resnet50/v1/full/v1-r50-20261216-01/manifest.json` |
| V2 | local `outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/best.pt` | local `outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/history.csv` | local `outputs/colorization/resnet50/v2/full/v2-r50-20261216-01/manifest.json` |
| V3 | local `outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/best.pt` | local `outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/history.csv` | local `outputs/colorization/resnet50/v3/full/v3-r50-20261216-01/manifest.json` |
| V4 | local `outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/best.pt` | local `outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/history.csv` | local `outputs/colorization/resnet50/v4/full/v4-r50-20261216-01/manifest.json` |

## Shared inference contract

- Start with the 200-class Phase 1 ResNet50 export at `outputs/runs/transfer_resnet50_finetune_4/encoder_best.pt` (SHA-256 `09fdbb8c8159a0fc708019bf135f4cbd63415fbde5c7e9f76bf421911d526c75`). Its five feature widths are 64, 256, 512, 1024 and 2048. All decoders have width 128 and four bilinear skip blocks.
- Use `outputs/splits/split_seed42_val0.15.json` and the ordered 800 validation IDs from `Multimodal-Fatima/CUB_train`, fingerprint `a25369cc2e51165b`. Use `src.data.image_processing.resize_with_padding` on RGB with Lanczos scaling, preserved aspect ratio, 224×224 centered canvas and fill (127, 127, 127). Disable augmentation for inference.
- Use `src.data.colorization.prepare_colorization_sample`. Keep RGB and grayscale in [0, 1]. Compute 0.299R + 0.587G + 0.114B, repeat on three channels, subtract (0.485, 0.456, 0.406) and divide by (0.229, 0.224, 0.225). The normalized FP32 input has shape [B, 3, 224, 224].
- V1, V2 and V3 emit sigmoid RGB in [0, 1]. V1 and V2 freeze the encoder. **V3 requires strict restoration of the entire saved model**, including the fine-tuned encoder parameters, running statistics and BatchNorm counters. Reapplying Phase 1 weights afterward destroys the learned state.
- V4 freezes the encoder. Its tanh output has shape [B, 2, 224, 224] and represents ab/128. Recover grayscale by reversing standardization and averaging the replicated channels. Convert gray to L, scale ab by 128 and reconstruct clamped RGB via `rgb_from_ab`. Target colors are unavailable at inference.

The following existing Python API works on these full run directories. Pass the actual model folder and version. The returned adapter supplies channel-first RGB to the audits.

```python
from pathlib import Path
from src.training.colorization_resnet50 import load_run, as_rgb

folder = Path("outputs/colorization/resnet50/v4/full/v4-r50-20261216-01")
model, checkpoint = load_run(folder, "v4", "full", device="cuda")
predict_rgb = as_rgb(model, "v4").eval()
```

## Current integration status

Stage 5 resolved the earlier duplicate handlers, V4-only dispatch, RGB-only benchmark and missing root evaluation entry point. Rana’s CLI now supports the four checked recipes. Basmala’s parser is canonical in `src/evaluation/phase2_cli.py`. The legacy entry point delegates to it. The selected V4 checkpoint remains fixed at epoch 12. No tuning study is required.

Use the [verified commands and results](rawan_resnet50_stage5_integration_results.md) and [team discussion guide](team_integration_changes.md). Use a fresh output destination and an explicit validation split. The [original handoff](https://github.com/RawanHanyy/deep-learning-from-pixels-to-language/tree/archive/rawan-resnet18-colorization/docs/rawan_resnet50_team_handoff.md) records the earlier implementation gaps. Paths marked local require separate artifacts.
