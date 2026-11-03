"""Reproduce transfer test evaluation and create deterministic Grad-CAM galleries.

Run: python -m src.evaluation.transfer --checkpoints <best.pt> <best.pt> ...
No training or model selection is performed. Existing teammate summaries are kept.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from src.data.image_processing import image_to_tensor
from src.evaluation.metrics import confusion_matrix
from src.evaluation.predictions import evaluate_loader, save_predictions
from src.models import load_classifier
from src.training.utils import resolve_device
from src.visualization.confusion import save_confusion_outputs
from src.visualization.gradcam_image import explain_loaded_image


class EvaluationImages(Dataset):
    def __init__(self, dataset, checkpoint):
        self.dataset, self.checkpoint = dataset, checkpoint

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row, ckpt = self.dataset[index], self.checkpoint
        return {"image": image_to_tensor(row["image"], size=ckpt["image_size"],
                                          mean=ckpt["mean"], std=ckpt["std"], augment=False),
                "label": int(row["label"]), "image_index": index}


def select_examples(labels, predicted, per_group=5):
    """First test-order examples per outcome, with different true species."""
    selected = []
    for correct in (True, False):
        seen = set()
        for index, (label, prediction) in enumerate(zip(labels, predicted)):
            if (int(label) == int(prediction)) != correct or int(label) in seen:
                continue
            selected.append((index, "correct" if correct else "wrong"))
            seen.add(int(label))
            if len(seen) >= per_group:
                break
    return selected


def run(checkpoints, output, batch_size=8, device="auto", examples=5, threads=4):
    from datasets import load_dataset
    torch.set_num_threads(threads)
    dev = resolve_device(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("Multimodal-Fatima/CUB_test", split="test")
    names = dataset.features["label"].names
    metadata = dataset.select_columns(["id", "file_name", "label"]).to_pandas()
    signature = hashlib.sha256(metadata.to_json(orient="records").encode()).hexdigest()
    rows, gallery = [], []
    for checkpoint in map(Path, checkpoints):
        print(f"Loading {checkpoint.parent.name} on {dev}", flush=True)
        model, ckpt = load_classifier(checkpoint, map_location=dev)
        model.to(dev).eval()
        if list(ckpt["class_names"]) != list(names):
            raise ValueError("Checkpoint class order differs from official test data")
        if ckpt["config"]["data"].get("subset"):
            raise ValueError("Refusing to treat a subset-trained/debug configuration as a full evaluation")
        folder = output / checkpoint.parent.name
        folder.mkdir(exist_ok=True)
        loader = DataLoader(EvaluationImages(dataset, ckpt), batch_size=batch_size,
                            shuffle=False, num_workers=0)

        def progress_batches():
            for i, batch in enumerate(loader):
                if i % 50 == 0:
                    print(f"{checkpoint.parent.name}: {i * batch_size}/{len(dataset)} images", flush=True)
                yield batch

        result = evaluate_loader(model, progress_batches(), dev, amp=False)
        predictions = result.pop("predictions")
        save_predictions(predictions, folder / "predictions_test.npz")
        labels = predictions["labels"].numpy()
        predicted = predictions["logits"].argmax(1).numpy()
        cm = confusion_matrix(labels, predicted, len(names))
        save_confusion_outputs(cm, names, folder, "test")
        original = json.loads((checkpoint.parent / "summary.json").read_text())
        differences = {k: result[k] - original[f"test_{k}"] for k in result
                       if f"test_{k}" in original}
        report = {"run": checkpoint.parent.name, "checkpoint": str(checkpoint.resolve()),
                  "split": "test", "n_images": len(dataset), "class_names": names,
                  "dataset_fingerprint": dataset._fingerprint, "metadata_sha256": signature,
                  "device": str(dev), "amp": False,
                  "image_size": ckpt["image_size"], "mean": ckpt["mean"], "std": ckpt["std"],
                  **result, "difference_from_teammate_summary": differences}
        (folder / "metrics_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        rows.append({"model": checkpoint.parent.name, "n_images": len(dataset), **result,
                     "parameters": original["n_params"], "training_minutes": original["train_time_min"],
                     "best_validation_accuracy": original["val_acc"]})
        pd.DataFrame(rows).to_csv(output / "transfer_results.csv", index=False)
        print(f"Completed metrics: {json.dumps(result)}", flush=True)
        for index, outcome in select_examples(labels, predicted, examples):
            row = dataset[index]
            image_dir = folder / "examples" / f"{outcome}_{index:04d}"
            image_dir.mkdir(parents=True, exist_ok=True)
            image_path = image_dir / "input.png"
            row["image"].convert("RGB").save(image_path)
            targets = [(None, "predicted")] if outcome == "correct" else [(None, "predicted"), (int(row["label"]), "true_class")]
            for target, target_name in targets:
                explanation = explain_loaded_image(model, ckpt, checkpoint, image_path,
                    image_dir / target_name, target=target, true_label=int(row["label"]), device=dev)
                gallery.append({"model": checkpoint.parent.name, "image_index": index,
                                "image_id": str(row["id"]), "file_name": row["file_name"],
                                "outcome": outcome, "target_type": target_name,
                                "true_class": names[int(row["label"])],
                                "predicted_class": explanation["predicted_class"],
                                "confidence": explanation["confidence"],
                                "all_zero_heatmap": explanation["all_zero_heatmap"],
                                "figure": str((image_dir / target_name / "gradcam.png").resolve())})
        pd.DataFrame(gallery).to_csv(output / "gallery_manifest.csv", index=False)
        print(f"Completed gallery: {checkpoint.parent.name}", flush=True)
    (output / "protocol.json").write_text(json.dumps({"dataset": "Multimodal-Fatima/CUB_test",
        "n_images": len(dataset), "metadata_sha256": signature,
        "selection": "First test-order correct/wrong examples with distinct true classes, 5 per outcome by default",
        "preprocessing": "Saved checkpoint size/mean/std, shared RGB resize with padding, no augmentation",
        "precision": "FP32; no AMP", "device": str(dev)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output", default="outputs/transfer_evaluation")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.batch_size, args.examples, args.threads) < 1:
        parser.error("Batch size, examples and threads must be positive")
    run(args.checkpoints, args.output, args.batch_size, args.device, args.examples, args.threads)
