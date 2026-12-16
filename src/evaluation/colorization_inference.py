
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.colorization import prepare_colorization_sample
from src.data.image_processing import resize_with_padding, to_pil_image
from src.models.colorization_lab import load_lab_checkpoint


def predict_colorization_image(
    checkpoint_path,
    encoder_checkpoint,
    image_path,
    output_path=None,
    device="auto",
):
    """
    Colorize one image using the trained V4 Lab model.

    Returns a dictionary containing the output image path
    and inference details.
    """
    checkpoint_path = Path(checkpoint_path)
    encoder_checkpoint = Path(encoder_checkpoint)
    image_path = Path(image_path)

    # Validate input files.
    for path, description in (
        (checkpoint_path, "V4 checkpoint"),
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

    # Load the existing V4 architecture and trained weights.
    model, checkpoint = load_lab_checkpoint(
        encoder_checkpoint,
        checkpoint_path,
        device=device,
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
    gray = sample["gray"].unsqueeze(0).to(device)

    # Generate normalized Lab chroma and reconstruct RGB.
    with torch.inference_mode():
        predicted_ab = model(model_input)
        colorized = model.rgb_from_ab(predicted_ab, gray)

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
    output_image.save(output_path)

    return {
        "input": str(image_path),
        "output": str(output_path),
        "device": str(device),
        "image_size": output_image.size,
        "experiment": checkpoint["experiment"],
        "epoch": checkpoint["epoch"],
    }