"""Check a frozen Phase 1 encoder on one RGB bird image."""

import argparse
from pathlib import Path

import torch

from src.data.image_processing import image_to_tensor
from src.models.checkpoint import load_classifier, load_encoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    if args.checkpoint.name == "best.pt":
        classifier, saved = load_classifier(args.checkpoint, map_location="cpu")
        encoder = classifier.encoder
        preprocessing = saved
    else:
        encoder, preprocessing = load_encoder(
            args.checkpoint, map_location="cpu", freeze=True
        )

    image_size = preprocessing.get("image_size")
    if image_size is None:
        raise ValueError("Checkpoint does not contain image_size")

    mean = preprocessing.get("mean")
    std = preprocessing.get("std")

    # This is needed even if the checkpoint came from the classifier loader.
    encoder.requires_grad_(False)
    encoder.eval()

    image = image_to_tensor(
        args.image,
        size=image_size,
        mean=mean,
        std=std,
        augment=False,
    ).unsqueeze(0)

    with torch.inference_mode():
        features = encoder(image)

    frozen = all(not parameter.requires_grad for parameter in encoder.parameters())
    in_eval_mode = not encoder.training

    print("image size:", image_size)
    print("mean:", mean)
    print("std:", std)
    print("input shape:", tuple(image.shape))
    print("pooled feature shape:", tuple(features.shape))
    print("encoder feature_dim:", encoder.feature_dim)
    print("frozen:", frozen)
    print("eval mode:", in_eval_mode)

    if features.shape != (1, encoder.feature_dim):
        raise RuntimeError("Pooled feature shape does not match encoder.feature_dim")
    if not frozen or not in_eval_mode:
        raise RuntimeError("Encoder is not frozen and in eval mode")


if __name__ == "__main__":
    main()