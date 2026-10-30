"""Small helpers: seeding, device choice, atomic checkpoint writes."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id: int):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    return torch.device(name)


def atomic_save(obj, path):
    """Write to a temp file first so a crash never leaves a corrupt ckpt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def unique_dir(base: Path, name: str) -> Path:
    """outputs/runs/name, name_2, name_3 ... (never overwrite a finished run)."""
    candidate, i = base / name, 2
    while candidate.exists():
        candidate = base / f"{name}_{i}"
        i += 1
    return candidate
