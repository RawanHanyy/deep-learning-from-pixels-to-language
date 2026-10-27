"""Reusable image-processing utilities for CUB-200-2011."""

import re
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import random
from dataclasses import dataclass
import numpy as np
import torch

IMAGE_SIZE = 224
PADDING_COLOR = (127, 127, 127)
DIRECTION_PATTERN = re.compile(r"\b(left|right)\b", re.IGNORECASE)


@dataclass(frozen=True)
class AugmentationConfig:
    """
    Configuration for caption-aware image augmentation.

    1.0 means no change for zoom, brightness,
    contrast and saturation.
    """
    rotation_degrees: float = 10.0
    zoom_range: tuple = (0.90, 1.10)
    translate_fraction: float = 0.05
    brightness_range: tuple = (0.85, 1.15)
    contrast_range: tuple = (0.85, 1.15)
    saturation_range: tuple = (0.90, 1.10)
    blur_probability: float = 0.10
    blur_radius_range: tuple = (0.3, 1.0)
    hflip_probability: float = 0.5


DEFAULT_AUGMENTATION = AugmentationConfig()

CONSERVATIVE_AUGMENTATION = AugmentationConfig(
    rotation_degrees=5.0,
    zoom_range=(1.0, 1.0),
    translate_fraction=0.0,
    brightness_range=(0.95, 1.05),
    contrast_range=(0.95, 1.05),
    saturation_range=(1.0, 1.0),
    blur_probability=0.0,
    hflip_probability=0.0,
)


def to_pil_image(image_value):
    """
    Convert common Hugging Face image representations
    into an independent PIL image copy.
    """
    if isinstance(image_value, Image.Image):
        image_value.load()
        return image_value.copy()

    if isinstance(image_value, dict):
        image_bytes = image_value.get("bytes")
        image_path = image_value.get("path")

        if image_bytes is not None:
            with Image.open(BytesIO(image_bytes)) as image:
                image.load()
                return image.copy()

        if image_path:
            with Image.open(image_path) as image:
                image.load()
                return image.copy()

    if isinstance(image_value, (str, Path)):
        with Image.open(image_value) as image:
            image.load()
            return image.copy()

    raise TypeError(
        f"Unsupported image type: {type(image_value).__name__}"
    )


def resize_with_padding(image, size=IMAGE_SIZE, fill=PADDING_COLOR):
    """
    Resize an image without distorting its aspect ratio,
    then center it on a square canvas.
    """
    image = image.convert("RGB")

    resized = ImageOps.contain(
        image,
        (size, size),
        method=Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB",
        (size, size),
        color=fill
    )

    left = (size - resized.width) // 2
    top = (size - resized.height) // 2

    canvas.paste(resized, (left, top))

    return canvas


def captions_mention_direction(captions):
    """
    Return True if any caption contains
    the whole word 'left' or 'right'.
    """
    if captions is None:
        return False

    if isinstance(captions, str):
        captions = [captions]

    return any(
        DIRECTION_PATTERN.search(caption)
        for caption in captions
        if isinstance(caption, str)
    )


def augment_pil_image(
    image,
    seed=None,
    captions=None,
    config=DEFAULT_AUGMENTATION,
):
    """
    Caption-aware image augmentation.

    Applies zoom, rotation, translation, optional horizontal
    flip, brightness, contrast, saturation and mild blur.

    Horizontal flip is allowed only when captions are provided
    and none contains 'left' or 'right'.
    """
    rng = random.Random(seed)

    image = image.convert("RGB")
    width, height = image.size

    # Sample random values before applying transformations.
    zoom = rng.uniform(*config.zoom_range)
    angle = rng.uniform(
        -config.rotation_degrees,
        config.rotation_degrees,
    )
    shift_x = rng.uniform(
        -config.translate_fraction,
        config.translate_fraction,
    ) * width
    shift_y = rng.uniform(
        -config.translate_fraction,
        config.translate_fraction,
    ) * height

    flip_draw = rng.random()

    brightness = rng.uniform(*config.brightness_range)
    contrast = rng.uniform(*config.contrast_range)
    saturation = rng.uniform(*config.saturation_range)

    blur_draw = rng.random()
    blur_radius = rng.uniform(*config.blur_radius_range)

    # Zoom while keeping the canvas size unchanged.
    if abs(zoom - 1.0) > 1e-6:
        zoomed = image.resize(
            (
                max(1, round(width * zoom)),
                max(1, round(height * zoom)),
            ),
            resample=Image.Resampling.BICUBIC,
        )

        canvas = Image.new(
            "RGB",
            (width, height),
            color=PADDING_COLOR,
        )

        canvas.paste(
            zoomed,
            (
                (width - zoomed.width) // 2,
                (height - zoomed.height) // 2,
            ),
        )

        image = canvas

    # Rotation.
    if abs(angle) > 1e-6:
        image = image.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            fillcolor=PADDING_COLOR,
        )

    # Translation.
    if abs(shift_x) > 1e-6 or abs(shift_y) > 1e-6:
        image = image.transform(
            (width, height),
            Image.Transform.AFFINE,
            (1, 0, -shift_x, 0, 1, -shift_y),
            resample=Image.Resampling.BICUBIC,
            fillcolor=PADDING_COLOR,
        )

    # Caption-aware horizontal flipping.
    flip_allowed = (
        captions is not None
        and not captions_mention_direction(captions)
    )

    if flip_allowed and flip_draw < config.hflip_probability:
        image = ImageOps.mirror(image)

    # Color transformations.
    image = ImageEnhance.Brightness(image).enhance(brightness)
    image = ImageEnhance.Contrast(image).enhance(contrast)
    image = ImageEnhance.Color(image).enhance(saturation)

    # Occasional Gaussian blur.
    if blur_draw < config.blur_probability:
        image = image.filter(
            ImageFilter.GaussianBlur(radius=blur_radius)
        )

    return image


def image_to_tensor(
    image_value,
    size=IMAGE_SIZE,
    augment=False,
    mean=None,
    std=None,
    captions=None,
    aug_config=None,
    seed=None,
):
    """
    Convert an image into a CHW float32 PyTorch tensor.

    Pixel values are in [0, 1] before optional
    mean/std normalization.
    """

    # Step 1: Convert the input into an RGB PIL image.
    image = to_pil_image(image_value).convert("RGB")

    # Step 2: Apply augmentation only if requested.
    if augment:
        image = augment_pil_image(
            image,
            seed=seed,
            captions=captions,
            config=aug_config or DEFAULT_AUGMENTATION,
        )

    # Step 3: Resize with padding to a square image.
    image = resize_with_padding(image, size=size)

    # Step 4: Convert pixels from 0-255 into 0-1.
    array = np.asarray(image, dtype=np.float32) / 255.0

    # Step 5: Convert HWC NumPy array into CHW tensor.
    tensor = (
        torch.from_numpy(array.copy())
        .permute(2, 0, 1)
    )

    # Step 6: Validate optional normalization arguments.
    if (mean is None) != (std is None):
        raise ValueError(
            "Provide both mean and std, or neither."
        )

    if mean is not None:
        if len(mean) != 3 or len(std) != 3:
            raise ValueError("Expected three RGB values")

        if any(value <= 0 for value in std):
            raise ValueError("std values must be positive")

        mean_tensor = torch.tensor(
            mean, dtype=torch.float32
        ).view(3, 1, 1)

        std_tensor = torch.tensor(
            std, dtype=torch.float32
        ).view(3, 1, 1)

        tensor = (tensor - mean_tensor) / std_tensor

    return tensor
