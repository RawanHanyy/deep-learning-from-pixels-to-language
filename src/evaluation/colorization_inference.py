
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.colorization import prepare_colorization_sample
from src.data.image_processing import resize_with_padding, to_pil_image
from src.evaluation.colorization_checkpoint import load_colorizer, repo_path, validate_rgb


def predict_colorization_image(
    checkpoint_path,
    encoder_checkpoint,
    image_path,
    output_path=None,
    device="auto",
    version=None,
):
    """
    Colorize one image using the specified RGB or Lab model.

    Returns a dictionary containing the output image path
    and inference details.
    """
    checkpoint_path = repo_path(checkpoint_path)
    encoder_checkpoint = repo_path(encoder_checkpoint)
    image_path = Path(image_path)

    # Validate input files.
    for path, description in (
        (checkpoint_path, "Colorization checkpoint"),
        (encoder_checkpoint, "Encoder checkpoint"),
        (image_path, "Input image"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{description} not found: {path}")

    # Resolve inference device.
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    model, checkpoint, version = load_colorizer(
        checkpoint_path, device, version=version, encoder_checkpoint=encoder_checkpoint,
    )

    # Recover the preprocessing settings used during training.
    size = int(checkpoint["size"])
    normalization = checkpoint["normalization"]

    mean = normalization["mean"]
    std = normalization["std"]

    # Load and resize the original image exactly as during training.
    image = resize_with_padding(
        to_pil_image(image_path).convert("RGB"),
        size=size,
    )

    # Reuse the shared dataset preprocessing.
    sample = prepare_colorization_sample(
        image,
        mean=mean,
        std=std,
    )

    model_input = sample["input"].unsqueeze(0).to(device)
    # V4 uses the existing RGBAdapter to derive lightness from normalized gray.
    with torch.inference_mode():
        colorized = validate_rgb(model(model_input), model_input)

    # Convert the output tensor into a PIL RGB image.
    colorized = colorized.squeeze(0).cpu().clamp(0, 1)

    output_array = (
        colorized.permute(1, 2, 0).numpy() * 255
    ).round().astype(np.uint8)

    output_image = Image.fromarray(output_array)

    # Choose default output location if none was provided.
    if output_path is None:
        output_path = (
            Path("outputs/predictions")
            / f"{image_path.stem}_colorized.png"
        )
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_format = Image.registered_extensions().get(output_path.suffix.lower())
    if image_format is None:
        raise ValueError("Use a supported output extension such as .png")
    with output_path.open("xb") as stream:
        output_image.save(stream, format=image_format)

    return {
        "input": str(image_path),
        "output": str(output_path),
        "device": str(device),
        "image_size": output_image.size,
        "version": version,
        "experiment": checkpoint.get("experiment", version),
        "epoch": checkpoint["epoch"],
    }