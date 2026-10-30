"""Adapter between the shared data pipeline (``src/data``) and the trainer.

It never re-implements preprocessing: images come from ``CUBCaptionDataset``
(teammate 1). This module only decides *which* images go to which split,
builds the normalisation statistics and wraps everything in DataLoaders.

If the data owner publishes a shared split file, point ``data.split_file`` at
it and every teammate trains/evaluates on exactly the same images. Until then
a deterministic stratified split is generated and cached under
``data.cache_dir`` so it can be committed and shared.
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.caption_processing import (
    apply_caption_cleaning,
    attach_cleaned_captions,
    build_caption_table,
    extract_captions,
)
from src.data.datasets import CUBCaptionDataset
from src.data.image_processing import (
    CONSERVATIVE_AUGMENTATION,
    DEFAULT_AUGMENTATION,
)
from src.training.utils import worker_init_fn

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------- metadata
def load_hf_datasets(data_cfg):
    from datasets import load_dataset

    train = load_dataset(data_cfg.hf_train, split="train")
    test = load_dataset(data_cfg.hf_test, split="test")
    return train, test


def build_metadata(hf_ds) -> pd.DataFrame:
    """One row per image: image_index, id, file_name, label, description."""
    if hasattr(hf_ds, "select_columns"):          # real HF dataset (no decoding)
        frame = hf_ds.select_columns(
            ["id", "label", "file_name", "description"]
        ).to_pandas()
    else:                                          # list of dicts (unit tests)
        frame = pd.DataFrame(
            [{k: r[k] for k in ("id", "label", "file_name", "description")}
             for r in hf_ds]
        )
    frame.insert(0, "image_index", np.arange(len(frame), dtype=np.int64))
    return frame


def class_names_of(hf_ds, metadata: pd.DataFrame) -> List[str]:
    feature = getattr(getattr(hf_ds, "features", {}), "get", lambda k: None)("label")
    names = getattr(feature, "names", None)
    if names:
        return list(names)
    return [str(x) for x in sorted(metadata["label"].unique())]


def with_cleaned_captions(metadata: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Run the shared caption-cleaning pipeline and attach the result."""
    table = apply_caption_cleaning(build_caption_table(metadata, split_name))
    result = attach_cleaned_captions(metadata, table)

    # An image whose captions were *all* excluded would be rejected by the
    # dataset. Classification does not need text, so fall back to the raw
    # captions (they are only used for the "no flip if left/right" rule).
    empty = result["description_cleaned"].map(len) == 0
    if empty.any():
        logger.warning("%d image(s) had no usable caption; using raw captions",
                       int(empty.sum()))
        result.loc[empty, "description_cleaned"] = result.loc[
            empty, "description"
        ].map(extract_captions)
    return result


# -------------------------------------------------------------------- split
def make_stratified_split(labels: Sequence[int], val_fraction: float, seed: int):
    """Per-class shuffle -> (train_indices, val_indices), both sorted."""
    labels = np.asarray(labels)
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    for cls in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == cls))
        n_val = int(round(len(members) * val_fraction))
        n_val = min(max(n_val, 1), max(len(members) - 1, 0))
        val_idx.extend(members[:n_val].tolist())
        train_idx.extend(members[n_val:].tolist())
    return sorted(train_idx), sorted(val_idx)


def load_split_file(path, n_train_images: int):
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    train = raw.get("train_indices", raw.get("train"))
    val = raw.get("val_indices", raw.get("val"))
    if train is None or val is None:
        raise ValueError(f"{path} needs 'train_indices' and 'val_indices'")
    train, val = sorted(map(int, train)), sorted(map(int, val))
    if set(train) & set(val):
        raise ValueError("train and val indices overlap in the split file")
    if max(train + val) >= n_train_images or min(train + val) < 0:
        raise ValueError("split file has indices outside the training set")
    return train, val


def get_split(data_cfg, labels):
    n = len(labels)
    if data_cfg.split_file:
        logger.info("Using shared split file %s", data_cfg.split_file)
        return load_split_file(data_cfg.split_file, n)

    cache = Path(data_cfg.cache_dir) / (
        f"split_seed{data_cfg.split_seed}_val{data_cfg.val_fraction}.json"
    )
    if cache.exists():
        return load_split_file(cache, n)
    train, val = make_stratified_split(labels, data_cfg.val_fraction,
                                       data_cfg.split_seed)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({
        "train_indices": train, "val_indices": val,
        "seed": data_cfg.split_seed, "val_fraction": data_cfg.val_fraction,
        "note": "indices into the Hugging Face *train* dataset; the test "
                "split is the whole Hugging Face test dataset.",
    }))
    logger.info("Saved new stratified split to %s", cache)
    return train, val


# ---------------------------------------------------------------- batching
def collate_classification(batch):
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "image_index": torch.tensor([b["image_index"] for b in batch]),
    }


# ----------------------------------------------------------- normalisation
def _indices_hash(indices) -> str:
    return hashlib.md5(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()[:10]


def compute_mean_std(hf_train, metadata, train_indices, cache_dir,
                     batch_size=128, num_workers=2, size=64):
    """Per-channel mean/std over the *training* images only (no leakage).

    Computed on 64x64 thumbnails (statistics barely change with resolution and
    it is ~12x faster) and cached on disk.
    """
    cache = Path(cache_dir) / f"mean_std_{_indices_hash(train_indices)}.json"
    if cache.exists():
        stats = json.loads(cache.read_text())
        return tuple(stats["mean"]), tuple(stats["std"])

    dataset = CUBCaptionDataset(hf_train, metadata, train_indices,
                                augment=False, size=size)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                        collate_fn=collate_classification)
    total = torch.zeros(3, dtype=torch.float64)
    total_sq = torch.zeros(3, dtype=torch.float64)
    count = 0
    for batch in loader:
        x = batch["image"].double()
        total += x.sum(dim=(0, 2, 3))
        total_sq += (x ** 2).sum(dim=(0, 2, 3))
        count += x.shape[0] * x.shape[2] * x.shape[3]
    mean = total / count
    std = (total_sq / count - mean ** 2).clamp_min(1e-12).sqrt()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist()}))
    return tuple(mean.tolist()), tuple(std.tolist())


# ------------------------------------------------------------------ result
@dataclass
class ClassificationData:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    class_names: List[str]
    mean: Optional[tuple]
    std: Optional[tuple]
    sizes: dict

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


def build_classification_data(data_cfg, hf_train=None, hf_test=None,
                              seed: int = 42) -> ClassificationData:
    """Create train / val / test loaders. ``hf_*`` can be injected for tests."""
    if hf_train is None or hf_test is None:
        hf_train, hf_test = load_hf_datasets(data_cfg)

    train_meta = with_cleaned_captions(build_metadata(hf_train), "train")
    test_meta = with_cleaned_captions(build_metadata(hf_test), "test")
    class_names = class_names_of(hf_train, train_meta)

    train_idx, val_idx = get_split(data_cfg, train_meta["label"].to_numpy())
    test_idx = list(range(len(hf_test)))

    if data_cfg.subset:  # fast debugging runs
        rng = np.random.RandomState(data_cfg.split_seed)
        n = int(data_cfg.subset)
        train_idx = sorted(rng.permutation(train_idx)[:n].tolist())
        val_idx = sorted(rng.permutation(val_idx)[: max(n // 3, 1)].tolist())
        test_idx = sorted(rng.permutation(test_idx)[: max(n // 3, 1)].tolist())

    if data_cfg.normalization == "dataset":
        mean, std = compute_mean_std(
            hf_train, train_meta, train_idx, data_cfg.cache_dir,
            num_workers=data_cfg.num_workers,
        )
    elif data_cfg.normalization == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        mean = std = None

    aug_cfg = {"default": DEFAULT_AUGMENTATION,
               "conservative": CONSERVATIVE_AUGMENTATION,
               "none": None}[data_cfg.augmentation]

    common = dict(size=data_cfg.image_size, mean=mean, std=std)
    train_ds = CUBCaptionDataset(hf_train, train_meta, train_idx,
                                 augment=aug_cfg is not None,
                                 aug_config=aug_cfg, **common)
    val_ds = CUBCaptionDataset(hf_train, train_meta, val_idx, augment=False, **common)
    test_ds = CUBCaptionDataset(hf_test, test_meta, test_idx, augment=False, **common)

    generator = torch.Generator().manual_seed(seed)
    pin = torch.cuda.is_available()
    kw = dict(batch_size=data_cfg.batch_size, num_workers=data_cfg.num_workers,
              collate_fn=collate_classification, pin_memory=pin,
              worker_init_fn=worker_init_fn,
              persistent_workers=data_cfg.num_workers > 0)
    return ClassificationData(
        train_loader=DataLoader(train_ds, shuffle=True, drop_last=True,
                                generator=generator, **kw),
        val_loader=DataLoader(val_ds, shuffle=False, **kw),
        test_loader=DataLoader(test_ds, shuffle=False, **kw),
        class_names=class_names, mean=mean, std=std,
        sizes={"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
    )
