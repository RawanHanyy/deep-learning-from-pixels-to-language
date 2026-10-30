"""Typed experiment configuration loaded from YAML.

Unknown keys raise an error (a typo such as ``learing_rate`` must not be
silently ignored), and any value can be overridden from the command line with
``--set train.lr=0.0005``.
"""

import re
from dataclasses import MISSING, dataclass, field, fields, is_dataclass, asdict
from pathlib import Path
from typing import Any, Optional

import yaml


class _FloatSafeLoader(yaml.SafeLoader):
    """``yaml.safe_load`` reads ``1e-5`` as the *string* "1e-5" (YAML 1.1 wants a
    dot and a signed exponent). This loader reads it as a float, so
    ``lr: 1e-5`` in a config or in ``--set train.lr=1e-5`` just works."""


_FloatSafeLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+][0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."),
)


def load_yaml_text(text: str):
    return yaml.load(text, Loader=_FloatSafeLoader)


def read_yaml(path):
    with open(path, "r", encoding="utf-8") as fh:
        return load_yaml_text(fh.read())


@dataclass
class DataConfig:
    hf_train: str = "Multimodal-Fatima/CUB_train"
    hf_test: str = "Multimodal-Fatima/CUB_test"
    image_size: int = 224
    val_fraction: float = 0.15
    split_file: Optional[str] = None      # shared split from the data owner
    split_seed: int = 42
    batch_size: int = 64
    num_workers: int = 2
    augmentation: str = "default"         # default | conservative | none
    normalization: str = "dataset"        # dataset | imagenet | none
    cache_dir: str = "outputs/splits"
    subset: Optional[int] = None          # debug: use only N train images


@dataclass
class ModelConfig:
    encoder: str = "scratch_cnn"
    encoder_params: dict = field(default_factory=dict)
    head_dropout: float = 0.3
    head_hidden_dim: int = 0


@dataclass
class TrainConfig:
    epochs: int = 60
    optimizer: str = "adamw"              # adamw | sgd
    lr: float = 1e-3
    weight_decay: float = 0.05
    momentum: float = 0.9                 # sgd only
    scheduler: str = "cosine"             # cosine | none
    warmup_epochs: int = 3
    min_lr_ratio: float = 0.01
    label_smoothing: float = 0.1
    grad_clip: Optional[float] = 5.0
    amp: bool = True                      # mixed precision (CUDA only)
    early_stopping_patience: int = 15     # 0 disables
    seed: int = 42
    device: str = "auto"                  # auto | cpu | cuda
    evaluate_test: bool = True            # evaluate best ckpt on test at the end


@dataclass
class TrackingConfig:
    backend: str = "mlflow"               # mlflow | none
    experiment_name: str = "cub-classification"
    tracking_uri: str = "sqlite:///mlflow.db"  # local MLflow DB (file store is deprecated)
    log_checkpoints: bool = True


@dataclass
class ExperimentConfig:
    name: str = "scratch_cnn"
    task: str = "classification"
    output_dir: str = "outputs/runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _build(cls, data: Any, path: str = ""):
    data = data or {}
    if not isinstance(data, dict):
        raise ValueError(f"'{path or 'config'}' must be a mapping")
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(
            f"Unknown key(s) {sorted(unknown)} in '{path or 'config'}'. "
            f"Valid keys: {sorted(known)}"
        )
    kwargs = {}
    for name, f in known.items():
        if name not in data:
            continue
        nested = f.default_factory is not MISSING and is_dataclass(f.default_factory)
        kwargs[name] = (
            _build(f.default_factory, data[name], f"{path}.{name}".strip("."))
            if nested else data[name]
        )
    return cls(**kwargs)


def apply_overrides(raw: dict, overrides) -> dict:
    """Apply ``["train.lr=0.01", ...]`` to a raw config dict."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like key.path=value")
        key, value = item.split("=", 1)
        node = raw
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = load_yaml_text(value)
    return raw


def set_by_path(raw: dict, dotted_key: str, value) -> dict:
    """Set ``raw['a']['b'] = value`` for ``'a.b'`` without a string round-trip."""
    node = raw
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value
    return raw


def load_config(path=None, overrides=None) -> ExperimentConfig:
    raw = {}
    if path is not None:
        raw = read_yaml(path) or {}
    raw = apply_overrides(raw, overrides)
    cfg = _build(ExperimentConfig, raw)
    _validate(cfg)
    return cfg


def _validate(cfg: ExperimentConfig):
    if cfg.data.augmentation not in {"default", "conservative", "none"}:
        raise ValueError("data.augmentation must be default|conservative|none")
    if cfg.data.normalization not in {"dataset", "imagenet", "none"}:
        raise ValueError("data.normalization must be dataset|imagenet|none")
    if not 0.0 < cfg.data.val_fraction < 0.5:
        raise ValueError("data.val_fraction must be in (0, 0.5)")
    if cfg.train.optimizer not in {"adamw", "sgd"}:
        raise ValueError("train.optimizer must be adamw|sgd")
    if cfg.train.scheduler not in {"cosine", "none"}:
        raise ValueError("train.scheduler must be cosine|none")
    if cfg.tracking.backend not in {"mlflow", "none"}:
        raise ValueError("tracking.backend must be mlflow|none")
    if cfg.train.epochs < 1:
        raise ValueError("train.epochs must be >= 1")


def save_config(cfg: ExperimentConfig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)


def flatten(d: dict, prefix: str = "") -> dict:
    """{'a': {'b': 1}} -> {'a.b': 1} (used for logging hyper-parameters)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_from_dict(raw: dict) -> ExperimentConfig:
    cfg = _build(ExperimentConfig, raw)
    _validate(cfg)
    return cfg
