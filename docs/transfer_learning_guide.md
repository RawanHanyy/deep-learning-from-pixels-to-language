# Transfer Learning — Task 1.2

This adds ImageNet-pretrained ResNet18/ResNet50 to the existing `BaseEncoder` registry, without replacing the scratch CNN. The pretrained encoder produces five spatial feature maps for downstream tasks, and a pooled vector for classification.

## Experiments

1. ResNet18 with frozen backbone (feature extraction baseline).
2. ResNet18 fine-tuned end-to-end.
3. ResNet50 fine-tuned end-to-end.

All use the project's existing split, label handling, checkpointing, MLflow, training curves and evaluation framework. ImageNet normalization is used for the pretrained variants. **Run settings are starting configurations, not measured results.**

Commands (from repo root after installing `requirements.txt`):

```powershell
python -m pytest -q tests
python -m src.cli summary --config configs/cls_transfer_resnet18_finetune.yaml
python -m src.cli train --task classification --config configs/cls_transfer_resnet18_frozen.yaml
python -m src.cli train --task classification --config configs/cls_transfer_resnet18_finetune.yaml
python -m src.cli train --task classification --config configs/cls_transfer_resnet50_finetune.yaml
```

The first use of a `pretrained: true` encoder downloads ImageNet weights; requires internet. Training runs use `outputs/runs/` and consume time and GPU resources. Do not use test accuracy to tune or select models: compare validation metrics, then report test metrics for the selected model(s). Compare to the independently trained scratch-CNN baseline on identical dataset splits.

For each experiment record validation/test accuracy, macro precision/recall/F1, top-5 accuracy, best epoch, duration and parameter count. Plot training/validation curves and report the learning strategy (frozen vs fine-tuned) and hyperparameters. The project's GrAD-CAM requirement still needs a heatmap-generation implementation, not just a `gradcam_layer` accessor.

The frozen encoder is held in eval mode so its BatchNorm statistics cannot drift during head-only training. Encoder checkpoints may also be loaded with `in_channels=1` for grayscale images.
