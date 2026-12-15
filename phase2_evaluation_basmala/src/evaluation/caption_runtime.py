"""Torch / Hugging Face parts of the caption benchmark.

Reuses Mariam's checkpoint layout (``best.pt`` + ``config.yaml`` + vocab) and
Phase 1 helpers, so nothing about her training code is duplicated or changed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.data.caption_processing import (
    apply_caption_cleaning, attach_cleaned_captions, build_caption_table,
)
from src.data.image_processing import image_to_tensor
from src.evaluation.caption_test import TEST_DATASET, load_saved_models
from src.training.loaders import build_metadata, load_split_file
from src.training.utils import resolve_device


def _cleaned(hf_ds, name: str):
    meta = build_metadata(hf_ds)
    table = apply_caption_cleaning(build_caption_table(meta, name))
    return attach_cleaned_captions(meta, table)


def load_train_captions(run_dir: Path):
    """Cleaned captions of the *training* images of the shared split.

    Returns ``(image_indices, captions_per_image, hf_train)``.
    """
    from datasets import load_dataset
    import yaml
    config = yaml.safe_load((Path(run_dir) / "config.yaml").read_text(encoding="utf-8"))
    hf_train = load_dataset(config["data"]["hf_train"], split="train")
    saved = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    train_idx, _ = load_split_file(saved["split_file"], len(hf_train))
    meta = _cleaned(hf_train, "hf_train").set_index("image_index")
    keep = [i for i in train_idx if meta.at[i, "description_cleaned"]]
    return keep, [list(meta.at[i, "description_cleaned"]) for i in keep], hf_train


@torch.inference_mode()
def encode_images(run_dir: Path, hf_ds, indices, device_name="cpu", batch_size=32,
                  cache: Path | None = None) -> np.ndarray:
    """Pooled features from the run's frozen Phase 1 encoder (cached on disk)."""
    if cache is not None and Path(cache).is_file():
        arr = np.load(cache)
        if len(arr) == len(indices):
            return arr
    device = resolve_device(device_name)
    _, _, _, encoder, meta, _ = load_saved_models(Path(run_dir), device)
    blocks = []
    for start in range(0, len(indices), batch_size):
        group = indices[start:start + batch_size]
        x = torch.stack([image_to_tensor(hf_ds[int(i)]["image"], size=meta["image_size"],
                                         mean=meta["mean"], std=meta["std"], augment=False)
                         for i in group]).to(device)
        blocks.append(encoder(x).float().cpu().numpy())
        print(f"  encoded {min(start + batch_size, len(indices))}/{len(indices)}", end="\r", flush=True)
    arr = np.concatenate(blocks)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, arr)
    return arr


def load_test_images():
    """Returns ``(hf_test, loader)``; ``loader(image_id) -> PIL`` for galleries."""
    from datasets import load_dataset
    hf_test = load_dataset(TEST_DATASET, split="test")
    ids = {str(r): i for i, r in enumerate(hf_test["id"])}

    def loader(image_id):
        i = ids.get(str(image_id))
        return None if i is None else hf_test[i]["image"].convert("RGB")
    return hf_test, loader, ids


def retrieval_inputs(run_dir: Path, preds_json: Path, device_name="cpu", cache_dir=None):
    """Everything ``caption_benchmark.retrieval_baseline`` needs."""
    cache_dir = Path(cache_dir) if cache_dir else None
    train_idx, train_caps, hf_train = load_train_captions(run_dir)
    hf_test, _, id_to_index = load_test_images()
    data = json.loads(Path(preds_json).read_text(encoding="utf-8"))
    test_ids = sorted(data)
    test_idx = [int(data[i]["image_index"]) for i in test_ids]
    tr = encode_images(run_dir, hf_train, train_idx, device_name,
                       cache=cache_dir / "train_features.npy" if cache_dir else None)
    te = encode_images(run_dir, hf_test, test_idx, device_name,
                       cache=cache_dir / "test_features.npy" if cache_dir else None)
    return tr, train_caps, te, test_ids
