"""Validation-only evidence for the four ResNet50 colorization experiments."""
import csv
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.evaluation.colorization_audit import evaluate_validation, psnr_from_mse
from src.training.colorization_resnet50 import as_rgb, config_for, load_run, pre, v1, verified_loaders

VERSIONS = ("v1", "v2", "v3", "v4")
FIXED_IDS = (15, 569, 1100, 1642, 2166, 2719, 3276, 3830, 4351, 4894, 5448, 5992,
             5039, 2041, 3705, 2616)


def full_inputs(runs):
    """Check the budgets and source identities of all four runs before any ranking."""
    if set(runs) != set(VERSIONS):
        raise ValueError("Comparison not ready. Supply exactly four completed full runs.")
    manifests = {}
    for version in VERSIONS:
        path = Path(runs[version]).resolve()
        if path.parent != pre.OUTPUT / version / "full":
            raise ValueError(f"{version} must be a full run. Smoke runs are ineligible.")
        if not all((path / f).is_file() for f in ("manifest.json", "history.csv", "best.pt")):
            raise ValueError(f"Incomplete full run for {version}")
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        p = manifest["provenance"]
        cfg = p["config"]
        expected = (v1.resolve_config("full", 8) if version == "v1"
                    else config_for(version, "full", 8))
        if (manifest["status"] != "complete" or manifest["experiment"] != pre.EXPERIMENT
                or cfg != expected or p["run_id"] != path.name
                or p["output"] != path.relative_to(pre.ROOT).as_posix()
                or p["source_run"] != pre.SOURCE or p["encoder"] != "resnet50"
                or p["classifier_sha256"] != pre.CLASSIFIER_SHA
                or p["encoder_sha256"] != pre.ENCODER_SHA
                or p["dataset"] != "Multimodal-Fatima/CUB_train"
                or p["dataset_fingerprint"] != pre.FINGERPRINT
                or p["ordered_indices_sha256"] != pre.INDEX_SHA
                or p["split_file_sha256"] != pre.sha256(pre.ROOT / pre.SPLIT)
                or tuple(p["mean"]) != pre.MEAN or tuple(p["std"]) != pre.STD
                or (p["train_count"], p["val_count"]) != (5194, 800)):
            raise ValueError(f"Incompatible full run for {version}")
        with (path / "history.csv").open(encoding="utf-8", newline="") as f:
            history = list(csv.DictReader(f))
        tracked = pre.OUTPUT / "mlruns" / p["mlflow_run_id"] / "artifacts"
        if ([int(r["epoch"]) for r in history] != list(range(1, 16))
                or not all(math.isfinite(float(v)) for r in history for v in r.values())
                or manifest["best_epoch"] != int(min(history, key=lambda r: float(r["val_mae"]))["epoch"])
                or any(pre.sha256(path / f) != pre.sha256(tracked / f)
                       for f in ("manifest.json", "history.csv"))
                or (version != "v1" and pre.sha256(path / "history.csv") != manifest["history_sha256"])):
            raise ValueError(f"Incomplete or inconsistent history for {version}")
        manifest["history_best_mae"] = min(float(r["val_mae"]) for r in history)
        manifests[version] = manifest
    return manifests


def paired_vs_v1(rows):
    """Same-image MAE differences and percentile intervals, seed 42, 2,000 draws."""
    ids = pre.verify_split(pre.ROOT / pre.SPLIT)[1]
    for version in VERSIONS:
        if [r["image_index"] for r in rows[version]] != ids:
            raise ValueError("Expected exactly the 800 validation IDs in split order")
        for key in ("gray_mae", "gray_mse", "target_channel_range"):
            if not np.allclose([r[key] for r in rows[version]], [r[key] for r in rows["v1"]],
                               rtol=0, atol=2e-6):
                raise ValueError(f"Reference mismatch for {version}")
    rng = np.random.default_rng(42)
    base = np.array([r["model_mae"] for r in rows["v1"]])
    results = []
    for version in VERSIONS[1:]:
        delta = np.array([r["model_mae"] for r in rows[version]]) - base
        means = delta[rng.integers(0, len(ids), (2000, len(ids)))].mean(axis=1)
        lo, hi = np.quantile(means, [0.025, 0.975])
        results.append(dict(version=version, mean_delta_mae=float(delta.mean()),
                            wins_vs_v1=int((delta < 0).sum()), ties=int((delta == 0).sum()),
                            losses_vs_v1=int((delta > 0).sum()), low=float(lo), high=float(hi)))
    return results


def compare_full(runs, device="cuda"):
    """Re-evaluate one strict checkpoint at a time on one identical validation loader."""
    manifests = full_inputs(runs)
    _, val = verified_loaders(v1.resolve_config("full", 8))
    ids = val.dataset.indices
    if not set(FIXED_IDS).issubset(ids):
        raise ValueError("Gallery IDs missing")
    samples = [val.dataset[ids.index(i)] for i in FIXED_IDS]
    inputs = torch.stack([s["input"] for s in samples])
    images = {k: torch.stack([s[k] for s in samples]) for k in ("gray", "target")}
    rows, table = {}, []
    for version in VERSIONS:
        path = Path(runs[version])
        model, ckpt = load_run(path, version, "full", device)
        model = as_rgb(model, version)
        evidence = evaluate_validation(model, val, device)
        if not all(math.isfinite(v) for r in evidence for v in r.values()):
            raise ValueError("Non-finite validation evidence")
        mae = float(np.mean([r["model_mae"] for r in evidence]))
        if (ckpt["epoch"] != manifests[version]["best_epoch"]
                or ckpt["best_val_mae"] != manifests[version]["history_best_mae"]
                or not math.isclose(mae, ckpt["best_val_mae"], abs_tol=2e-6)):
            raise ValueError(f"Saved validation result differs for {version}")
        rows[version] = evidence
        with torch.inference_mode():
            images[version] = torch.cat([model(x.to(device)).cpu() for x in inputs.split(4)])
        del model, ckpt
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        table.append(dict(version=version, rgb_mae=mae,
                          pooled_psnr_db=psnr_from_mse(np.mean([r["model_mse"] for r in evidence])),
                          mean_image_psnr_db=float(np.mean([r["model_psnr_db"] for r in evidence])),
                          beats_gray=sum(r["model_mae"] < r["gray_mae"] for r in evidence),
                          channel_range=float(np.mean([r["pred_channel_range"] for r in evidence])),
                          train_batch=manifests[version]["provenance"]["config"]["batch_size"]))
    paired = paired_vs_v1(rows)
    return sorted(table, key=lambda t: t["rgb_mae"]), paired, rows, images
