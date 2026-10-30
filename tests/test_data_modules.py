from dataclasses import replace
import numpy as np
import pandas as pd
from PIL import Image

from src.data.caption_processing import (apply_caption_cleaning, attach_cleaned_captions,
                                         build_caption_table, extract_captions)
from src.data.image_processing import (CONSERVATIVE_AUGMENTATION, image_to_tensor)


def _meta():
    return pd.DataFrame({
        "image_index": [0, 1], "id": ["a", "b"], "label": [0, 1], "file_name": ["a.jpg", "b.jpg"],
        "description": ["A small  BIRD with a red beak\n\nok\nwings on the left side", ""]})


def test_extract_and_clean_captions():
    assert extract_captions("one two three\n\n four five six ") == ["one two three", "four five six"]
    table = apply_caption_cleaning(build_caption_table(_meta(), "train"))
    assert table["is_usable"].tolist() == [True, True, True]
    out = attach_cleaned_captions(_meta(), table)
    assert out.loc[0, "description_cleaned"] == [
    "A small BIRD with a red beak",
    "ok",
    "wings on the left side",
]
    assert out.loc[1, "description_cleaned"] == []


def test_image_to_tensor_shape_and_normalisation():
    img = Image.fromarray(np.full((40, 60, 3), 128, dtype=np.uint8))
    t = image_to_tensor(img, size=32, augment=False)
    assert tuple(t.shape) == (3, 32, 32) and 0 <= t.min() and t.max() <= 1
    n = image_to_tensor(img, size=32, mean=(0.5,) * 3, std=(0.25,) * 3)
    assert np.allclose(
    n.numpy(),
    (t.numpy() - 0.5) / 0.25,
    atol=1e-6,
)


def test_no_flip_when_caption_mentions_side():
    arr = np.zeros((32, 32, 3), dtype=np.uint8); arr[:, :16] = 255      # left half white
    img = Image.fromarray(arr)
    cfg = replace(CONSERVATIVE_AUGMENTATION, hflip_probability=1.0)
    t = image_to_tensor(img, size=32, augment=True, captions=["beak on the left"], aug_config=cfg)
    assert t[:, :, :16].mean() > t[:, :, 16:].mean()                    # not flipped
    t = image_to_tensor(img, size=32, augment=True, captions=["a red beak"], aug_config=cfg)
    assert t[:, :, :16].mean() < t[:, :, 16:].mean()                    # flipped
