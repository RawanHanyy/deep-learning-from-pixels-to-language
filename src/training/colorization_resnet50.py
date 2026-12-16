"""Independent ResNet50 V2–V4 runs using the pinned V1 inputs and historical methods."""
import csv
import json
import math
import platform
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import torch
import torch.nn.functional as F
import torchvision
import yaml

from src.data.colorization import HF_TRAIN, load_colorization_loaders
from src.evaluation.colorization_v4_audit import RGBAdapter
from src.models.colorization import build_colorization_model
from src.models.colorization_lab import build_lab_model
from src.training import colorization_preflight as pre
from src.training import colorization_resnet50_v1 as v1
from src.training.colorization import seed_everything, v1_loss
from src.training.colorization_v2 import centered_channel_l1
from src.training.colorization_v3 import make_optimizer, rgb_loss
from src.training.colorization_v4 import lab_loss

METHODS = {
    "v2": dict(method="v2_rgb_chroma", loss="rgb_l1_plus_0.2_mse_plus_chroma_l1",
               chroma_weight=0.3, clip=None),
    "v3": dict(method="v3_unfrozen_encoder", encoder_lr=1e-5, clip=5.0, frozen=False),
    "v4": dict(method="v4_lab_ab", loss="normalized_ab_l1_plus_rgb_l1",
               chroma_weight=1.0, rgb_weight=0.2, clip=5.0),
}


def config_for(version, mode="smoke", batch_size=None):
    if version not in METHODS or mode not in ("smoke", "full"):
        raise ValueError("Expected v2, v3 or v4 and smoke or full")
    path = pre.ROOT / f"configs/colorization_resnet50_{version}.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    budgets = {key: cfg.pop(key) for key in ("smoke", "full")}
    if batch_size is not None:
        cfg["batch_size"] = batch_size
    for key, budget in budgets.items():
        shared = v1.resolve_config(key, cfg["batch_size"])
        expected = {**shared, "version": version, **METHODS[version]}
        if {**cfg, "mode": key, **budget} != expected:
            raise ValueError(f"Unverified {version} configuration")
    return {**cfg, "mode": mode, **budgets[mode]}


def build_initial(cfg, export, device):
    build = build_lab_model if cfg["version"] == "v4" else build_colorization_model
    model, meta = build(pre.ROOT / pre.ENCODER, device=device, frozen=cfg["frozen"],
                        decoder_width=cfg["decoder_width"])
    if (meta != export["meta"] or model.encoder.architecture != "resnet50"
            or any(p.requires_grad == cfg["frozen"] for p in model.encoder.parameters())):
        raise ValueError("Invalid initial encoder or freeze policy")
    pre.check_state(model.encoder.state_dict(), export["state_dict"])
    return model


def verified_loaders(cfg):
    ids = pre.verify_split(pre.ROOT / pre.SPLIT)
    loaders = load_colorization_loaders(
        pre.ROOT / pre.SPLIT, size=cfg["size"], batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"], mean=pre.MEAN, std=pre.STD,
        subset=cfg["subset"], include_test=False)
    pre.verify_loaders(*loaders, ids, cfg["subset"])
    return loaders


def prepare(cfg):
    if cfg != config_for(cfg["version"], cfg["mode"], cfg["batch_size"]):
        raise ValueError("Recipe mismatch")
    if not torch.cuda.is_available() or torch.get_default_dtype() != torch.float32:
        raise RuntimeError("CUDA and FP32 required")
    export = pre.verify_export()
    seed_everything(cfg["seed"])
    model = build_initial(cfg, export, cfg["device"])
    loaders = verified_loaders(cfg)
    if cfg["frozen"]:
        optimizer = torch.optim.AdamW([dict(group_name="decoder", params=[
            p for p in model.parameters() if p.requires_grad])],
            lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        optimizer = make_optimizer(model, cfg["encoder_lr"], cfg["lr"], cfg["weight_decay"])
    check_groups(model, optimizer, cfg)
    return model, export, loaders, optimizer


def check_groups(model, optimizer, cfg):
    expected = {"decoder": cfg["lr"]}
    if not cfg["frozen"]:
        expected["encoder"] = cfg["encoder_lr"]
    seen = set()
    for group in optimizer.param_groups:
        name = group["group_name"]
        ids = {id(p) for p in group["params"]}
        wanted = {id(p) for k, p in model.named_parameters()
                  if p.requires_grad and k.startswith("encoder.") == (name == "encoder")}
        if (not ids or ids != wanted or seen & ids or len(ids) != len(group["params"])
                or expected.pop(name, None) != group["lr"]
                or group["weight_decay"] != cfg["weight_decay"]):
            raise ValueError("Invalid optimizer group")
        seen.update(ids)
    if expected or seen != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Incomplete optimizer groups")


def objective(model, raw, target, gray, cfg):
    """Always return reconstructed RGB alongside the differentiable objective."""
    if cfg["version"] == "v4":
        loss, chroma, mae, rgb = lab_loss(raw, target, gray, model,
                                           cfg["chroma_weight"], cfg["rgb_weight"])
        return rgb, dict(loss=loss, chroma_mae=chroma, mae=mae, mse=F.mse_loss(rgb, target))
    if cfg["version"] == "v2":
        base, mae, mse = v1_loss(raw, target)
        chroma = centered_channel_l1(raw, target)
        return raw, dict(loss=base + cfg["chroma_weight"] * chroma,
                         chroma_mae=chroma, mae=mae, mse=mse)
    return raw, dict(loss=rgb_loss(raw, target), mae=F.l1_loss(raw, target),
                     mse=F.mse_loss(raw, target))


def as_rgb(model, version):
    if version == "v4":
        return RGBAdapter(model, pre.MEAN, pre.STD).to(next(model.parameters()).device).eval()
    return model.eval()


def check_encoder(model, initial, frozen):
    """Compare frozen states exactly. V3 must update both weights and BN statistics."""
    if frozen:
        pre.check_state(model.encoder.state_dict(), initial)
        if model.encoder.training or any(p.grad is not None for p in model.encoder.parameters()):
            raise RuntimeError("Frozen encoder received gradients or entered train mode")
    else:
        if not any(not torch.equal(p.detach().cpu(), initial[k])
                   for k, p in model.encoder.named_parameters()):
            raise ValueError("V3 encoder parameters did not change")
        for k, buf in model.encoder.named_buffers():
            if k.endswith("num_batches_tracked") and buf.item() <= initial[k].item():
                raise ValueError(f"Inactive V3 BatchNorm at {k}")


def load_run(path, version, mode, device="cpu"):
    """Restore the selected state strictly, keeping V3's learned encoder updates."""
    path = Path(path)
    if version == "v1":
        return v1.load_v1(path, mode, device)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    origin = manifest["provenance"]
    cfg = origin["config"]
    n = (32, 8) if mode == "smoke" else (5194, 800)
    if (manifest["status"] != "complete" or origin["run_id"] != path.name
            or cfg != config_for(version, mode, cfg["batch_size"])
            or origin["encoder"] != "resnet50" or origin["source_run"] != pre.SOURCE
            or origin["encoder_sha256"] != pre.ENCODER_SHA
            or origin["classifier_sha256"] != pre.CLASSIFIER_SHA
            or origin["dataset_fingerprint"] != pre.FINGERPRINT
            or origin["ordered_indices_sha256"] != pre.INDEX_SHA
            or (origin["train_count"], origin["val_count"]) != n):
        raise ValueError("Checkpoint version, mode or provenance mismatch")
    pre.verify_split(pre.ROOT / pre.SPLIT)
    ck = pre.checked_load(path / "best.pt", manifest["best_sha256"])
    if (ck["provenance"] != origin or ck["experiment"] != cfg["method"]
            or ck["epoch"] != manifest["best_epoch"] or ck["frozen"] != cfg["frozen"]
            or ck["size"] != cfg["size"] or ck["decoder_width"] != cfg["decoder_width"]
            or ck["encoder_checkpoint"] != pre.ENCODER
            or ck["normalization"] != {"mean": pre.MEAN, "std": pre.STD}):
        raise ValueError("Incompatible checkpoint")
    export = pre.verify_export()
    model = build_initial(cfg, export, device)
    model.load_state_dict(ck["model_state"], strict=True)
    model.eval()
    check_encoder(model, export["state_dict"], cfg["frozen"])
    return model, ck


def _epoch(model, loader, cfg, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if model.encoder.training != (training and not cfg["frozen"]):
        raise RuntimeError("Incorrect encoder mode")
    totals = {}
    n = 0
    first = None
    torch.cuda.synchronize()
    start = time.perf_counter()
    for batch in loader:
        x, y, gray = (batch[k].to(cfg["device"]) for k in ("input", "target", "gray"))
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad(set_to_none=True)
            pred, terms = objective(model, model(x), y, gray, cfg)
            values = torch.stack(list(terms.values())).detach()
            if pred.shape != y.shape or not values.isfinite().all():
                raise FloatingPointError("Invalid RGB output or non-finite objective")
            if training:
                terms["loss"].backward()
                if cfg["clip"]:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"],
                                                  error_if_nonfinite=True)
                elif not torch.stack([p.grad.norm() for p in model.parameters()
                                      if p.requires_grad]).isfinite().all():
                    raise FloatingPointError("Non-finite gradients")
                optimizer.step()
        n += len(x)
        for name, value in zip(terms, values.tolist()):
            totals[name] = totals.get(name, 0.) + value * len(x)
        if first is None:
            torch.cuda.synchronize()
            first = time.perf_counter() - start
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if n != len(loader.dataset) or not n:
        raise ValueError("Incomplete epoch")
    row = {k: total / n for k, total in totals.items()}
    row["psnr"] = -10 * math.log10(max(row["mse"], 1e-12))
    return row, elapsed, first


def _save_best(path, model, provenance, row):
    cfg = provenance["config"]
    extras = {k: cfg[k] for k in ("chroma_weight", "rgb_weight", "encoder_lr") if k in cfg}
    if cfg["version"] == "v3":
        extras["decoder_lr"] = cfg["lr"]
    torch.save(dict(model_state=model.state_dict(), encoder_checkpoint=pre.ENCODER,
                    frozen=cfg["frozen"], decoder_width=cfg["decoder_width"], size=cfg["size"],
                    normalization=dict(mean=pre.MEAN, std=pre.STD), epoch=row["epoch"],
                    best_val_mae=row["val_mae"], experiment=cfg["method"],
                    provenance=provenance, loss_name=cfg["loss"], **extras), path)


def _source_record(version):
    files = [f"configs/colorization_resnet50_{version}.yaml",
             "src/training/colorization_resnet50.py", "src/training/colorization_preflight.py",
             "src/training/colorization_resnet50_v1.py", "src/training/colorization.py",
             "src/training/colorization_v2.py", "src/training/colorization_v3.py",
             "src/training/colorization_v4.py", "src/models/colorization.py",
             "src/models/colorization_lab.py", "src/data/colorization.py",
             "src/data/image_processing.py", "src/models/checkpoint.py",
             "src/models/pretrained_resnet.py", "src/evaluation/colorization_v4_audit.py"]
    revision = subprocess.check_output(
        ["git", "-c", f"safe.directory={pre.ROOT.as_posix()}", "rev-parse", "HEAD"],
        cwd=pre.ROOT, text=True).strip()
    return revision, {f: pre.sha256(pre.ROOT / f) for f in files}


def run(version, mode="smoke", *, run_id=None, batch_size=None, allow_full=False):
    """Run one version. Every launch verifies the Phase 1 export from disk."""
    if mode == "full" and allow_full is not True:
        raise ValueError("Full training disabled unless allow_full=True")
    cfg = config_for(version, mode, batch_size)
    run_id = uuid4().hex if run_id is None else run_id
    output = pre.destination(pre.OUTPUT / version, mode, run_id)
    revision, hashes = _source_record(version)
    model, export, (train, val), optimizer = prepare(cfg)
    output.mkdir(parents=True, exist_ok=False)

    from mlflow import MlflowClient
    from mlflow.entities import Metric

    client = MlflowClient(tracking_uri=v1.TRACKING_URI)
    experiment = client.get_experiment_by_name(pre.EXPERIMENT)
    if experiment is None:
        raise RuntimeError("Missing Stage 2 MLflow experiment")
    name = f"R50_{cfg['method']}_{mode}_{run_id}"
    tracking_id = client.create_run(experiment.experiment_id, run_name=name, tags={
        "mode": mode, "version": version, "source_run": pre.SOURCE,
        "run_type": "live_training", "git_revision": revision}).info.run_id
    groups = [dict(name=g["group_name"], lr=g["lr"], weight_decay=g["weight_decay"],
                   parameters=sum(p.numel() for p in g["params"])) for g in optimizer.param_groups]
    provenance = dict(
        config=cfg, version=version, method=cfg["method"], run_id=run_id, mlflow_run_id=tracking_id,
        encoder="resnet50", source_run=pre.SOURCE, encoder_sha256=pre.ENCODER_SHA,
        classifier=pre.CLASSIFIER, classifier_sha256=pre.CLASSIFIER_SHA,
        mean=list(pre.MEAN), std=list(pre.STD), dataset=HF_TRAIN,
        dataset_fingerprint=pre.FINGERPRINT, ordered_indices_sha256=pre.INDEX_SHA,
        split_file_sha256=pre.sha256(pre.ROOT / pre.SPLIT),
        train_count=len(train.dataset), val_count=len(val.dataset),
        output=output.relative_to(pre.ROOT).as_posix(), optimizer_groups=groups,
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),
        git_revision=revision, initial_encoder_entries=len(export["state_dict"]))
    manifest = dict(
        provenance=provenance, status="running", experiment=pre.EXPERIMENT, run_name=name,
        timings_seconds=[], source_sha256=hashes, git_revision=revision,
        environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                         torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
                         gpu=torch.cuda.get_device_name()))
    manifest_file = output / "manifest.json"
    history_file = output / "history.csv"
    best_file = output / "best.pt"

    def save_manifest():
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    try:
        save_manifest()
        for k, value in {**cfg, "encoder_sha256": pre.ENCODER_SHA,
                         "dataset_fingerprint": pre.FINGERPRINT,
                         "ordered_indices_sha256": pre.INDEX_SHA}.items():
            client.log_param(tracking_id, k, str(value))
        best = math.inf
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for epoch in range(1, cfg["epochs"] + 1):
            train_metrics, train_time, first = _epoch(model, train, cfg, optimizer)
            check_encoder(model, export["state_dict"], cfg["frozen"])
            val_metrics, val_time, _ = _epoch(model, val, cfg)
            row = {"epoch": epoch, **{"train_" + k: v for k, v in train_metrics.items()},
                   **{"val_" + k: v for k, v in val_metrics.items()}}
            manifest["timings_seconds"].append(dict(train=train_time, val=val_time,
                                                    first_train_batch=first))
            pre.report_epoch(epoch, manifest["timings_seconds"][-1])
            if row["val_mae"] < best:
                best = row["val_mae"]
                manifest["best_epoch"] = epoch
                _save_best(best_file, model, provenance, row)
            with history_file.open("x" if epoch == 1 else "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                if epoch == 1:
                    writer.writeheader()
                writer.writerow(row)
            now = int(time.time() * 1000)
            client.log_batch(tracking_id, metrics=[Metric(k, v, now, epoch)
                             for k, v in row.items() if k != "epoch"])
            print(version, mode, row, flush=True)
        manifest.update(fit_seconds=time.perf_counter() - start,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        best_sha256=pre.sha256(best_file), history_sha256=pre.sha256(history_file),
                        status="complete")
        save_manifest()
        for file in (manifest_file, history_file):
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
