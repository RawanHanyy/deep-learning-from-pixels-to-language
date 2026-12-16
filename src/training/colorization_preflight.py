"""Pinned Phase 1 inputs for opt-in ResNet50 colorization experiments."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "transfer_resnet50_finetune_4"
ENCODER = f"outputs/runs/{SOURCE}/encoder_best.pt"
CLASSIFIER = f"outputs/runs/{SOURCE}/best.pt"
SPLIT = "outputs/splits/split_seed42_val0.15.json"
ENCODER_SHA = "09fdbb8c8159a0fc708019bf135f4cbd63415fbde5c7e9f76bf421911d526c75"
CLASSIFIER_SHA = "edfef8da12787b10e95d8812922107571bc4866507b44fb62f926bbea036ffb5"
INDEX_SHA = "4087993a518f257fecd9b0c963795b001b56d23c5d7a0cfe58ebc1e5c7b623e3"
FINGERPRINT = "a25369cc2e51165b"
OUTPUT = ROOT / "outputs/colorization/resnet50"
EXPERIMENT = "Rawan_Colorization_ResNet50"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def report_epoch(epoch, timings):
    """Emit cumulative allocator peaks and split timings to the persistent log."""
    print("EPOCH_STATS", json.dumps(dict(
        epoch=epoch, seconds=timings, free_bytes=shutil.disk_usage(OUTPUT).free,
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved())), flush=True)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_load(path, expected):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


def check_state(actual, expected):
    """Include BatchNorm counters, running statistics and all parameters."""
    if actual.keys() != expected.keys():
        raise ValueError("Encoder state keys differ")
    for key, tensor in actual.items():
        ref = expected[key]
        if tensor.dtype != ref.dtype or not torch.equal(tensor.detach().cpu(), ref):
            raise ValueError(f"Encoder state differs at {key}")


def verify_export():
    export = checked_load(ROOT / ENCODER, ENCODER_SHA)
    original = checked_load(ROOT / CLASSIFIER, CLASSIFIER_SHA)
    meta = export["meta"]
    if (export["encoder_name"] != "resnet50"
            or original["model_spec"]["encoder_name"] != "resnet50"
            or original["epoch"] != original["best_epoch"] or original["epoch"] != 19
            or meta["source_run"] != SOURCE or meta["val_acc"] != original["best_acc"]
            or meta["image_size"] != 224 or tuple(meta["mean"]) != MEAN
            or tuple(meta["std"]) != STD or len(export["state_dict"]) != 318):
        raise ValueError("Unexpected Phase 1 architecture, source or preprocessing")
    expected = {k.removeprefix("encoder."): v for k, v in original["model_state"].items()
                if k.startswith("encoder.")}
    check_state(export["state_dict"], expected)
    return export


def verify_split(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    train, val = data["train_indices"], data["val_indices"]
    indices = train + val
    if (data["seed"] != 42 or data["val_fraction"] != 0.15
            or len(train) != 5194 or len(val) != 800
            or any(type(i) is not int for i in indices)
            or sorted(indices) != list(range(5994))):
        raise ValueError("Invalid split indices or split settings")
    ordered = json.dumps([train, val], separators=(",", ":")).encode()
    if hashlib.sha256(ordered).hexdigest() != INDEX_SHA:
        raise ValueError("Ordered train/validation indices differ from Phase 1")
    return train, val


def verify_loaders(train, val, indices, subset):
    for loader, ids, limit, augment in (
        (train, indices[0], subset, True),
        (val, indices[1], subset // 4 if subset else None, False),
    ):
        dataset = loader.dataset
        if len(dataset.ds) != 5994 or dataset.ds._fingerprint != FINGERPRINT:
            raise ValueError("Unexpected CUB_train fingerprint or size")
        if dataset.indices != ids[:limit] or dataset.augment != augment:
            raise ValueError("Loader indices or augmentation differ from plan")


def destination(base, mode, run_id):
    if mode not in ("smoke", "full") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError("Invalid mode or run ID")
    path = base / mode / run_id
    if path.resolve() != path or path.exists():
        raise FileExistsError(f"Run destination occupied or redirected: {path}")
    return path
