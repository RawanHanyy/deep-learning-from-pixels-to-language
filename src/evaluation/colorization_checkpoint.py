"""Shared strict RGB inference for the CLI and Basmala's benchmark."""
from pathlib import Path

import torch

from src.models.colorization import build_colorization_model
from src.models.colorization_lab import load_lab_checkpoint
from src.training.colorization_resnet50 import as_rgb, load_run, pre

METHODS = {"v1_rgb_frozen": "v1", "v2_rgb_chroma": "v2",
           "v3_unfrozen_encoder": "v3", "v4_lab_ab": "v4"}
V2_LOSS = "rgb_l1_plus_0.2_mse_plus_chroma_l1"


def repo_path(path):
    return (pre.ROOT / Path(path)).resolve()


def checkpoint_version(ck):
    method = ck.get("experiment")
    if method in METHODS:
        version = METHODS[method]
    elif method is None and "provenance" not in ck:
        # The original V1/V2 trainers predate the experiment field.
        if ck.get("loss_name") == V2_LOSS and "chroma_weight" in ck:
            version = "v2"
        elif "loss_name" not in ck and "chroma_weight" not in ck:
            version = "v1"
        else:
            raise ValueError("Unrecognized historical RGB loss metadata")
    else:
        raise ValueError(f"Unsupported colorization experiment {method!r}")
    if ck.get("frozen") is not (version != "v3"):
        raise ValueError(f"Incorrect encoder freeze policy for {version}")
    return version


def _encoder_path(saved, override):
    if override is not None:
        return repo_path(override)
    # Historical checkpoints can contain a Windows path on another machine.
    parts = str(saved).replace("\\", "/").split("/")
    if "outputs" in parts:
        local = repo_path(Path(*parts[parts.index("outputs"):]))
        if local.is_file():
            return local
    return repo_path(saved)


def load_colorizer(path, device, *, version=None, encoder_checkpoint=None):
    """Return an eval-mode RGB model, its original metadata and the version."""
    path = repo_path(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model_state", "encoder_checkpoint", "frozen", "decoder_width",
                "size", "normalization", "epoch", "best_val_mae"}
    if not isinstance(ck, dict) or not required.issubset(ck):
        raise ValueError(f"Missing colorization checkpoint fields in {path}")
    actual = checkpoint_version(ck)
    if version is not None and actual != version:
        raise ValueError(f"Requested {version} but checkpoint contains {actual}")
    encoder = _encoder_path(ck["encoder_checkpoint"], encoder_checkpoint)
    if "provenance" in ck:
        origin = ck["provenance"]
        cfg = origin["config"]
        if (path.name != "best.pt" or origin["encoder"] != "resnet50"
                or origin["dataset"] != "Multimodal-Fatima/CUB_train"
                or origin["source_run"] != pre.SOURCE
                or origin["classifier_sha256"] != pre.CLASSIFIER_SHA
                or origin["val_count"] != 800 or origin["train_count"] != 5194
                or cfg["mode"] != "full" or cfg["batch_size"] != 8
                or origin["split_file_sha256"] != pre.sha256(pre.ROOT / pre.SPLIT)
                or tuple(origin["mean"]) != pre.MEAN or tuple(origin["std"]) != pre.STD
                or origin.get("version", "v1") != actual
                or origin.get("method", "v1_rgb_frozen") != ck["experiment"]
                or (actual != "v1" and ck.get("loss_name") != cfg["loss"])):
            raise ValueError("Expected a completed ResNet50 full run with matching method and split")
        if pre.sha256(encoder) != pre.ENCODER_SHA:
            raise ValueError("Incorrect ResNet50 Phase 1 encoder SHA-256")
        del ck
        model, ck = load_run(path.parent, actual, "full", device=device)
        if model.encoder.architecture != "resnet50":
            raise ValueError("Expected ResNet50 encoder")
    else:
        export = torch.load(encoder, map_location="cpu", weights_only=True)
        meta = export["meta"]
        if (export["encoder_name"] != "resnet18" or ck["size"] != meta["image_size"]
                or any(tuple(ck["normalization"][k]) != tuple(meta[k]) for k in ("mean", "std"))):
            raise ValueError("Historical checkpoint needs its matching ResNet18 encoder and normalization")
        if actual == "v4":
            model, ck = load_lab_checkpoint(encoder, path, device=device)
        else:
            model, _ = build_colorization_model(encoder, device=device, frozen=ck["frozen"],
                                                 decoder_width=ck["decoder_width"])
            model.load_state_dict(ck["model_state"], strict=True)
        if ck["frozen"]:
            pre.check_state(model.encoder.state_dict(), export["state_dict"])
        if actual == "v4":
            from src.evaluation.colorization_v4_audit import RGBAdapter
            return RGBAdapter(model, meta["mean"], meta["std"]).to(device).eval(), ck, actual
    return as_rgb(model, actual), ck, actual


def validate_rgb(output, inputs):
    if (output.shape != (inputs.shape[0], 3, *inputs.shape[2:])
            or not torch.isfinite(output).all() or output.min() < 0 or output.max() > 1):
        raise ValueError("Expected finite RGB predictions [B,3,H,W] in [0,1]")
    return output
