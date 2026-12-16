"""Verified frozen ResNet50 V1. Only an explicit full-run request may use 15 epochs."""
import json
import platform
import time
from uuid import uuid4

import torch
import torchvision
import yaml

from src.data.colorization import HF_TRAIN, load_colorization_loaders
from src.models.colorization import build_colorization_model
from src.training import colorization_preflight as pre
from src.training.colorization import fit_v1, seed_everything

CONFIG = pre.ROOT / "configs/colorization_resnet50_v1.yaml"
BASE = pre.OUTPUT / "v1"
TRACKING_URI = "sqlite:///" + (pre.OUTPUT / "mlflow.db").as_posix()


def resolve_config(mode="smoke", batch_size=None):
    if mode not in ("smoke", "full"):
        raise ValueError("Choose smoke or full")
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    schedule = {key: cfg.pop(key) for key in ("smoke", "full")}
    if schedule != {"smoke": {"epochs": 1, "subset": 32},
                    "full": {"epochs": 15, "subset": None}}:
        raise ValueError("Unexpected V1 schedule")
    if batch_size is not None:
        cfg["batch_size"] = batch_size
    if type(cfg["batch_size"]) is not int or cfg["batch_size"] < 1:
        raise ValueError("Expected positive integer batch size")
    expected = dict(encoder_checkpoint=pre.ENCODER, split_file=pre.SPLIT, size=224,
                    frozen=True, decoder_width=128, seed=42, lr=0.001, weight_decay=0.0001,
                    num_workers=0, device="cuda", precision="float32", optimizer="AdamW",
                    loss="rgb_l1_plus_0.2_mse", batch_size=cfg["batch_size"])
    if cfg != expected:
        raise ValueError("Configuration differs from the verified V1 recipe")
    return {**cfg, **schedule[mode], "mode": mode}


def prepare_v1(cfg):
    """Verify the actual files and both loaders before constructing the optimizer."""
    if cfg != resolve_config(cfg["mode"], cfg["batch_size"]):
        raise ValueError("Unverified V1 configuration")
    if not torch.cuda.is_available() or torch.get_default_dtype() != torch.float32:
        raise RuntimeError("V1 requires CUDA and FP32")
    export = pre.verify_export()
    indices = pre.verify_split(pre.ROOT / pre.SPLIT)
    seed_everything(cfg["seed"])
    model, meta = build_colorization_model(
        pre.ROOT / cfg["encoder_checkpoint"], device=cfg["device"],
        frozen=cfg["frozen"], decoder_width=cfg["decoder_width"])
    if (model.encoder.architecture != "resnet50" or meta != export["meta"]
            or any(p.requires_grad for p in model.encoder.parameters())):
        raise ValueError("Incorrect encoder or freeze settings")
    pre.check_state(model.encoder.state_dict(), export["state_dict"])
    loaders = load_colorization_loaders(
        pre.ROOT / cfg["split_file"], size=cfg["size"], batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"], mean=meta["mean"], std=meta["std"],
        subset=cfg["subset"], include_test=False)
    pre.verify_loaders(*loaders, indices, cfg["subset"])
    return model, export, loaders


def load_v1(path, mode, device="cpu"):
    """Strictly reload a completed run and reject smoke/full or encoder mix-ups."""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    provenance = manifest["provenance"]
    cfg = provenance["config"]
    if (manifest["status"] != "complete" or provenance["run_id"] != path.name
            or cfg != resolve_config(mode, cfg["batch_size"])
            or provenance["encoder_sha256"] != pre.ENCODER_SHA
            or provenance["ordered_indices_sha256"] != pre.INDEX_SHA
            or provenance["dataset_fingerprint"] != pre.FINGERPRINT):
        raise ValueError("Run identity or mode mismatch")
    pre.verify_split(pre.ROOT / pre.SPLIT)
    export = pre.verify_export()
    ckpt = pre.checked_load(path / "best.pt", manifest["best_sha256"])
    if (ckpt["provenance"] != provenance or ckpt["experiment"] != "v1_rgb_frozen"
            or ckpt["encoder_checkpoint"] != pre.ENCODER or not ckpt["frozen"]
            or ckpt["decoder_width"] != 128 or ckpt["size"] != 224
            or ckpt["normalization"] != {"mean": pre.MEAN, "std": pre.STD}):
        raise ValueError("Incompatible V1 checkpoint")
    model, _ = build_colorization_model(pre.ROOT / pre.ENCODER, device=device,
                                        frozen=True, decoder_width=cfg["decoder_width"])
    model.load_state_dict(ckpt["model_state"], strict=True)
    pre.check_state(model.encoder.state_dict(), export["state_dict"])
    return model.eval(), ckpt


def run_v1(mode="smoke", *, run_id=None, batch_size=None, allow_full=False):
    """Train a new run, never reuse an existing directory or an active MLflow run."""
    if mode == "full" and allow_full is not True:
        raise ValueError("Full training is disabled unless allow_full=True")
    cfg = resolve_config(mode, batch_size)
    run_id = uuid4().hex if run_id is None else run_id
    output = pre.destination(BASE, mode, run_id)
    model, export, (train, val) = prepare_v1(cfg)
    output.mkdir(parents=True, exist_ok=False)

    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=TRACKING_URI)
    experiment = client.get_experiment_by_name(pre.EXPERIMENT)
    exp_id = experiment.experiment_id if experiment else client.create_experiment(
        pre.EXPERIMENT, artifact_location=(pre.OUTPUT / "mlruns").as_uri())
    run_name = f"R50_V1_RGB_frozen_{mode}_{run_id}"
    tracking_id = client.create_run(exp_id, run_name=run_name, tags={
        "mode": mode, "source_run": pre.SOURCE, "run_type": "live_training",
    }).info.run_id
    provenance = {
        "config": cfg, "run_id": run_id, "mlflow_run_id": tracking_id,
        "encoder": "resnet50", "source_run": pre.SOURCE, "encoder_sha256": pre.ENCODER_SHA,
        "classifier": pre.CLASSIFIER, "classifier_sha256": pre.CLASSIFIER_SHA,
        "mean": list(pre.MEAN), "std": list(pre.STD), "dataset": HF_TRAIN,
        "dataset_fingerprint": pre.FINGERPRINT, "ordered_indices_sha256": pre.INDEX_SHA,
        "split_file_sha256": pre.sha256(pre.ROOT / pre.SPLIT),
        "train_count": len(train.dataset), "val_count": len(val.dataset),
        "output": output.relative_to(pre.ROOT).as_posix(),
    }
    manifest = {
        "provenance": provenance, "status": "running", "experiment": pre.EXPERIMENT,
        "run_name": run_name, "timings_seconds": [],
        "source_sha256": {name: pre.sha256(pre.ROOT / name) for name in (
            "configs/colorization_resnet50_v1.yaml", "src/training/colorization.py",
            "src/training/colorization_preflight.py", "src/training/colorization_resnet50_v1.py",
            "src/models/colorization.py", "src/data/colorization.py")},
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "torchvision": str(torchvision.__version__), "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name()},
    }
    manifest_file = output / "manifest.json"

    def save_manifest():
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def log_epoch(row, timings):
        pre.check_state(model.encoder.state_dict(), export["state_dict"])
        if model.encoder.training or any(p.grad is not None for p in model.encoder.parameters()):
            raise RuntimeError("Frozen encoder entered training or received gradients")
        manifest["timings_seconds"].append(timings)
        pre.report_epoch(row["epoch"], timings)
        for key, value in row.items():
            if key != "epoch":
                client.log_metric(tracking_id, key, float(value), step=row["epoch"])

    try:
        save_manifest()
        for key, value in {**cfg, "encoder_sha256": pre.ENCODER_SHA,
                           "dataset_fingerprint": pre.FINGERPRINT,
                           "ordered_indices_sha256": pre.INDEX_SHA}.items():
            client.log_param(tracking_id, key, str(value))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        _, history = fit_v1(
            model, train, val, cfg["device"], output, pre.ENCODER, export["meta"],
            cfg["frozen"], cfg["decoder_width"], cfg["size"], cfg["epochs"], cfg["lr"],
            weight_decay=cfg["weight_decay"], provenance=provenance, on_epoch=log_epoch)
        torch.cuda.synchronize()
        manifest.update(fit_seconds=time.perf_counter() - start,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        best_sha256=pre.sha256(output / "best.pt"),
                        best_epoch=min(history, key=lambda r: r["val_mae"])["epoch"],
                        status="complete")
        save_manifest()
        for file in (manifest_file, output / "history.csv"):
            client.log_artifact(tracking_id, str(file))
        client.set_tag(tracking_id, "best_sha256", manifest["best_sha256"])
        client.set_tag(tracking_id, "checkpoint", provenance["output"] + "/best.pt")
        client.set_terminated(tracking_id)
    except BaseException:
        manifest["status"] = "failed"
        save_manifest()
        client.set_terminated(tracking_id, status="FAILED")
        raise
    return output
