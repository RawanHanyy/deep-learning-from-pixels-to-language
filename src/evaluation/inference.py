"""Single-image inference for a trained classifier checkpoint."""

from pathlib import Path

import torch
from PIL import Image

from src.data.image_processing import image_to_tensor
from src.models import load_classifier
from src.training.utils import resolve_device


@torch.no_grad()
def predict_image(checkpoint, image_path, topk: int = 5, device: str = "auto"):
    """Return ``[(class_name, probability), ...]`` for one image file."""
    dev = resolve_device(device)
    model, ckpt = load_classifier(checkpoint, map_location=dev)
    model.to(dev).eval()
    image = Image.open(Path(image_path)).convert("RGB")
    x = image_to_tensor(
        image, size=ckpt["image_size"], augment=False,
        mean=ckpt["mean"], std=ckpt["std"],
    ).unsqueeze(0).to(dev)
    probs = torch.softmax(model(x), dim=1)[0]
    values, indices = probs.topk(min(topk, probs.numel()))
    names = ckpt["class_names"]
    return [(names[i], v) for i, v in zip(indices.tolist(), values.tolist())]
