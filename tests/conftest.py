import numpy as np
import pytest
from PIL import Image


def make_fake_hf(n_classes=4, per_class=6, seed=0, size=(60, 48)):
    """List of dicts that mimics the Hugging Face CUB records."""
    rng = np.random.RandomState(seed)
    rows = []
    for c in range(n_classes):
        for k in range(per_class):
            base = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            base[..., c % 3] = 60 + 40 * c           # class-dependent colour
            base += rng.randint(0, 30, base.shape, dtype=np.uint8)
            rows.append({
                "image": Image.fromarray(base),
                "label": c,
                "id": f"{c}_{k}",
                "file_name": f"bird_{c}_{k}.jpg",
                "description": "\n".join(
                    f"caption {j} of bird {c} with a red beak" for j in range(3)),
            })
    return rows


@pytest.fixture
def fake_train():
    return make_fake_hf(seed=0)


@pytest.fixture
def fake_test():
    return make_fake_hf(per_class=3, seed=1)
