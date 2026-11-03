"""Model-agnostic inference over a DataLoader.

``collect_predictions`` returns raw logits + labels. The shared evaluation
module (macro precision/recall/F1, confusion matrix) and Grad-CAM selection of
"correct vs wrong" examples are built on top of this output, so it is also
saved to disk as ``.npz`` after training.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.metrics import macro_precision_recall_f1


@torch.no_grad()
def collect_predictions(model, loader, device, amp=False) -> dict:
    model.eval()
    logits, labels, indices = [], [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == "cuda"):
            out = model(x)
        logits.append(out.float().cpu())
        labels.append(batch["label"])
        indices.append(batch["image_index"])
    return {
        "logits": torch.cat(logits),
        "labels": torch.cat(labels),
        "image_index": torch.cat(indices),
    }


def topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int = 1) -> float:
    k = min(k, logits.shape[1])
    top = logits.topk(k, dim=1).indices
    return (top == labels.unsqueeze(1)).any(dim=1).float().mean().item()


def summarize(predictions: dict, label_smoothing: float = 0.0) -> dict:
    """Calculate loss, accuracy, top-5, and macro classification metrics."""
    logits = predictions["logits"]
    labels = predictions["labels"]
    predicted_classes = logits.argmax(dim=1)

    macro_metrics = macro_precision_recall_f1(
        labels.detach().cpu().numpy(),
        predicted_classes.detach().cpu().numpy(),
        num_classes=logits.shape[1],
    )

    return {
        "loss": F.cross_entropy(logits, labels).item(),
        "acc": topk_accuracy(logits, labels, 1),
        "top5": topk_accuracy(logits, labels, 5),
        **macro_metrics,
    }


def evaluate_loader(model, loader, device, amp=False) -> dict:
    preds = collect_predictions(model, loader, device, amp)
    return {**summarize(preds), "predictions": preds}


def save_predictions(predictions: dict, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        logits=predictions["logits"].numpy(),
        labels=predictions["labels"].numpy(),
        image_index=predictions["image_index"].numpy(),
        preds=predictions["logits"].argmax(1).numpy(),
    )
