"""Exercise actual checkpoint loading and CLI image exports offline."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from src.cli import main
from src.models import build_classifier
from src.data.image_processing import image_to_tensor


@pytest.fixture
def example(tmp_path):
    torch.manual_seed(42)
    params = {"widths": [4, 8, 8, 16, 16], "blocks": [1, 1, 1, 1, 1]}
    model = build_classifier("scratch_cnn", params, 3)
    spec = {"encoder_name": "scratch_cnn", "encoder_params": params,
            "num_classes": 3, "head_dropout": 0.3, "head_hidden_dim": 0}
    ckpt = {"model_spec": spec, "model_state": model.state_dict(),
            "class_names": ["bird A", "bird B", "bird C"], "image_size": 64,
            "mean": [0.4, 0.5, 0.6], "std": [0.2, 0.3, 0.4]}
    path = tmp_path / "best.pt"
    torch.save(ckpt, path)
    pixels = np.zeros((30, 60, 3), dtype=np.uint8)
    pixels[:, :30] = [200, 60, 10]
    pixels[:, 30:] = [20, 140, 210]
    image_path = tmp_path / "example.png"
    Image.fromarray(pixels).save(image_path)
    return model.eval(), ckpt, path, image_path


@pytest.mark.parametrize("target", [None, 1])
def test_cli_checkpoint_overlay(example, tmp_path, target):
    model, ckpt, checkpoint, image_path = example
    output = tmp_path / ("predicted" if target is None else "target1")
    args = ["gradcam", "--checkpoint", str(checkpoint), "--image", str(image_path),
            "--output", str(output), "--true-label", "0", "--device", "cpu"]
    if target is not None:
        args += ["--target", str(target)]
    main(args)
    report = json.loads((output / "explanation.json").read_text())
    with Image.open(image_path) as image:
        x = image_to_tensor(image, size=64, mean=ckpt["mean"], std=ckpt["std"])
    with torch.no_grad():
        probabilities = model(x.unsqueeze(0)).softmax(1)[0]
    predicted = int(probabilities.argmax())
    assert report["predicted_index"] == predicted
    assert report["confidence"] == pytest.approx(float(probabilities[predicted]))
    assert report["target_index"] == (predicted if target is None else target)
    assert report["correct"] == (predicted == 0)
    heatmap = np.load(output / "heatmap.npy")
    assert heatmap.shape == (64, 64) and np.isfinite(heatmap).all()
    with Image.open(output / "overlay.png") as overlay:
        assert overlay.size == (64, 64)
    with Image.open(output / "gradcam.png") as figure:
        assert figure.width > figure.height


def test_invalid_label_does_not_write_outputs(example, tmp_path):
    from src.visualization.gradcam_image import explain_image
    _, _, checkpoint, image_path = example
    out = tmp_path / "invalid"
    with pytest.raises(ValueError, match="class indices"):
        explain_image(checkpoint, image_path, out, true_label=3, device="cpu")
    assert not out.exists()
