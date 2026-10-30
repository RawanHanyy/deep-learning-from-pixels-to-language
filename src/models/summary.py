"""Layer-by-layer description used for the architecture section of the report."""

import torch
from torch import nn


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters()
               if p.requires_grad or not trainable_only)


@torch.no_grad()
def describe_classifier(model, image_size: int = 224) -> str:
    """Table with output shape and parameter count of every top-level block."""
    rows, hooks = [], []

    def make_hook(name, module):
        def hook(_m, _inp, out):
            rows.append((name, tuple(out.shape[1:]), count_parameters(module)))
        return hook

    enc = model.encoder

    blocks = [("stem", enc.stem)]

    if hasattr(enc, "stages"):
    # Scratch CNN
     blocks += [
        (f"stage{i + 1}", stage)
        for i, stage in enumerate(enc.stages)
    ]

    else:
    # Pretrained ResNet18 / ResNet50
     blocks += [
        (name, getattr(enc, name))
        for name in ("layer1", "layer2", "layer3", "layer4")
        if hasattr(enc, name)
    ]
    blocks.append(("head", model.head))

    for name, module in blocks:
        hooks.append(module.register_forward_hook(make_hook(name, module)))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    model(torch.zeros(1, 3, image_size, image_size, device=device))
    model.train(was_training)
    for h in hooks:
        h.remove()

    lines = [f"{'block':<10}{'output (C,H,W)':<22}{'params':>12}", "-" * 44]
    for name, shape, n in rows:
        lines.append(f"{name:<10}{str(shape):<22}{n:>12,}")
    lines.append("-" * 44)
    lines.append(f"{'encoder':<32}{count_parameters(model.encoder):>12,}")
    lines.append(f"{'head':<32}{count_parameters(model.head):>12,}")
    lines.append(f"{'total':<32}{count_parameters(model):>12,}")
    return "\n".join(lines)
