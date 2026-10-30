"""Name -> encoder-class registry.

Lets a config file pick the backbone (``encoder: scratch_cnn`` or
``encoder: resnet50``) without the training code importing any of them.
"""

from typing import Callable, Dict

ENCODER_REGISTRY: Dict[str, Callable] = {}


def register_encoder(name: str):
    def decorator(cls):
        if name in ENCODER_REGISTRY and ENCODER_REGISTRY[name] is not cls:
            raise ValueError(f"Encoder '{name}' is already registered")
        ENCODER_REGISTRY[name] = cls
        return cls

    return decorator


def build_encoder(name: str, **params):
    if name not in ENCODER_REGISTRY:
        raise KeyError(
            f"Unknown encoder '{name}'. Available: {sorted(ENCODER_REGISTRY)}"
        )
    return ENCODER_REGISTRY[name](**params)
