"""Saving / loading of classifiers and of the bare encoder.

Every file stores the *recipe* (encoder name + params) next to the weights, so
a checkpoint can be loaded without access to the original config file.
"""

from pathlib import Path

import torch

from src.models.classifier import Classifier, build_classifier
from src.models.registry import build_encoder


def save_encoder(classifier: Classifier, path, meta: dict | None = None):
    """Write only the encoder weights (the artefact reused in Milestone 2)."""
    recipe = classifier.encoder_recipe
    payload = {
        "encoder_name": recipe["name"],
        "encoder_params": recipe["params"],
        "state_dict": classifier.encoder.state_dict(),
        "meta": meta or {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_encoder(path, map_location="cpu", freeze=False, in_channels=None):
    """Rebuild an encoder from an ``encoder_*.pt`` file.

    Returns ``(encoder, meta)``; ``meta`` holds mean/std/image_size.

    ``in_channels=1`` adapts an RGB-trained encoder to a grayscale input (the
    colorization task) by summing the first conv's weights over the colour
    channels. For a grey image repeated on 3 channels this gives exactly the
    same output as the RGB encoder, so the learned filters are kept.
    """
    payload = torch.load(path, map_location=map_location, weights_only=False)
    params = dict(payload["encoder_params"])
    state = dict(payload["state_dict"])
    trained_in = params.get("in_channels", 3)
    if in_channels is not None and in_channels != trained_in:
        if in_channels != 1:
            raise ValueError("only adaptation to in_channels=1 is supported")

        key = (
            "stem.0.0.weight" if payload["encoder_name"] == "scratch_cnn"
            else "stem.0.weight" if payload["encoder_name"] in {"resnet18", "resnet50"}
            else None
)
        if key is None:
            raise ValueError("grayscale adaptation unsupported for this encoder")


        if key not in state:
            raise KeyError(f"cannot adapt input channels: '{key}' not in state_dict")
        state[key] = state[key].sum(dim=1, keepdim=True)
        params["in_channels"] = 1

    # Use the saved weights without downloading ImageNet weights again.
    build_params = dict(params)

    if payload["encoder_name"] in {"resnet18", "resnet50"}:
        build_params["pretrained"] = False
    encoder = build_encoder(payload["encoder_name"], **build_params)
    encoder.load_state_dict(state)

    if freeze:
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False

    return encoder, payload.get("meta", {})


def load_classifier(path, map_location="cpu"):
    """Rebuild a full classifier from a ``best.pt`` / ``last.pt`` checkpoint.

    Returns ``(model, checkpoint_dict)``.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)

    spec = ckpt["model_spec"]

    build_params = dict(spec["encoder_params"])

    if spec["encoder_name"] in {"resnet18", "resnet50"}:
      build_params["pretrained"] = False

    model = build_classifier(
      spec["encoder_name"],
      build_params,
      spec["num_classes"],
      spec["head_dropout"],
      spec["head_hidden_dim"],
)

    model.load_state_dict(ckpt["model_state"])
    return model, ckpt
