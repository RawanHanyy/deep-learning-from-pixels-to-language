"""Generate a labeled Grad-CAM figure and auditable arrays for one image."""
import json
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.data.image_processing import image_to_tensor
from src.models import load_classifier
from src.training.utils import resolve_device
from src.visualization.gradcam import GradCAM


def explain_image(checkpoint, image_path, output_dir, target=None, true_label=None,
                  device="auto", alpha=0.4):
    """Save input/heatmap/overlay panels using checkpoint preprocessing.

    Target and optional true label are zero-based indices in checkpoint class
    order. Ground truth is user-supplied, never inferred from the filename.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("Overlay alpha must be between 0 and 1")
    dev = resolve_device(device)
    model, ckpt = load_classifier(checkpoint, map_location=dev)
    model.to(dev).eval()
    return explain_loaded_image(model, ckpt, checkpoint, image_path, output_dir,
                                target, true_label, dev, alpha)


def explain_loaded_image(model, ckpt, checkpoint, image_path, output_dir,
                         target=None, true_label=None, device="cpu", alpha=0.4):
    """Explain an image while reusing an already loaded model for a gallery."""
    if not 0 <= alpha <= 1:
        raise ValueError("Overlay alpha must be between 0 and 1")
    dev = torch.device(device)
    names = ckpt["class_names"]
    for label in (target, true_label):
        if label is not None and (isinstance(label, bool) or not isinstance(label, int)
                                  or not 0 <= label < len(names)):
            raise ValueError("Target and true label must be valid integer class indices")
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    # Build display pixels once, then normalize exactly those pixels for input.
    pixels = image_to_tensor(image, size=ckpt["image_size"], augment=False)
    mean, std = ckpt["mean"], ckpt["std"]
    if (mean is None) != (std is None):
        raise ValueError("Checkpoint must contain both mean and std, or neither")
    x = pixels.clone()
    if mean is not None:
        mean_t = torch.as_tensor(mean, dtype=x.dtype).reshape(-1, 1, 1)
        std_t = torch.as_tensor(std, dtype=x.dtype).reshape(-1, 1, 1)
        if len(mean_t) != 3 or len(std_t) != 3 or not torch.isfinite(mean_t).all() or not torch.isfinite(std_t).all() or (std_t <= 0).any():
            raise ValueError("Checkpoint normalization must contain three finite means and positive standard deviations")
        x = (x - mean_t) / std_t
    maps, logits = GradCAM(model)(x.unsqueeze(0).to(dev), target)
    if logits.shape[1] != len(names):
        raise ValueError("Checkpoint class names must match classifier outputs")
    probabilities = logits.softmax(dim=1)[0].cpu()
    predicted = int(probabilities.argmax())
    explained = predicted if target is None else target
    heatmap = maps[0].cpu().numpy()
    rgb = pixels.permute(1, 2, 0).numpy()
    colored = plt.get_cmap("inferno")(heatmap)[..., :3]
    # A zero heatmap should leave the image unchanged, not paint a false signal.
    opacity = alpha * heatmap[..., None]
    overlay = np.clip((1 - opacity) * rgb + opacity * colored, 0, 1)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint": str(Path(checkpoint).resolve()),
        "image": str(Path(image_path).resolve()),
        "class_names": names,
        "predicted_index": predicted, "predicted_class": names[predicted],
        "confidence": float(probabilities[predicted]),
        "target_index": explained, "target_class": names[explained],
        "target_probability": float(probabilities[explained]),
        "true_index": true_label,
        "true_class": names[true_label] if true_label is not None else None,
        "correct": predicted == true_label if true_label is not None else None,
        "image_size": ckpt["image_size"], "mean": mean, "std": std,
        "alpha": alpha, "all_zero_heatmap": bool(np.all(heatmap == 0)),
        "alignment": "Processed RGB input, including aspect-ratio-preserving padding",
    }
    caption = f"Predicted: {names[predicted]} ({probabilities[predicted]:.1%}) | Explained: {names[explained]}"
    if true_label is not None:
        caption += f" | True: {names[true_label]} | {'Correct' if report['correct'] else 'Wrong'}"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    try:
        axes[0].imshow(rgb)
        axes[0].set_title("Processed input (with padding)")
        plotted = axes[1].imshow(heatmap, cmap="inferno", vmin=0, vmax=1)
        axes[1].set_title("Grad-CAM" + (" (no positive signal)" if report["all_zero_heatmap"] else ""))
        fig.colorbar(plotted, ax=axes[1], fraction=0.046, pad=0.04)
        axes[2].imshow(overlay)
        axes[2].set_title("Heatmap overlay")
        for ax in axes:
            ax.axis("off")
        fig.suptitle(fill(caption, 115), fontsize=11)
        fig.tight_layout(rect=(0, 0.05, 1, 0.86))
        fig.text(0.5, 0.02, "Colors show relative positive contribution to the selected class score; not segmentation or causal proof.",
                 ha="center", fontsize=9)
        fig.savefig(output_dir / "gradcam.png", dpi=160)
    finally:
        plt.close(fig)
    Image.fromarray((overlay * 255).round().astype(np.uint8)).save(output_dir / "overlay.png")
    np.save(output_dir / "heatmap.npy", heatmap)
    (output_dir / "explanation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
