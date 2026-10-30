import json
from pathlib import Path

import pytest
import torch

from src.models import (build_classifier, build_encoder, load_classifier,
                        load_encoder, save_encoder, ENCODER_REGISTRY)
from src.models.summary import count_parameters, describe_classifier


@pytest.mark.parametrize("block_type", ["plain", "residual"])
def test_shapes(block_type):
    enc = build_encoder("scratch_cnn", block_type=block_type)
    x = torch.randn(2, 3, 224, 224)
    stages = enc.forward_stages(x)
    assert [tuple(s.shape[1:]) for s in stages] == [
        (32, 112, 112), (64, 56, 56), (128, 28, 28), (256, 14, 14), (512, 7, 7)]
    assert enc(x).shape == (2, enc.feature_dim) == (2, 512)
    assert enc.forward_features(x).shape == (2, 512, 7, 7)


def test_grayscale_input():
    enc = build_encoder("scratch_cnn", in_channels=1, widths=[8, 16, 16, 32, 32])
    assert enc(torch.randn(1, 1, 64, 64)).shape == (1, 32)


def test_invalid_args():
    with pytest.raises(ValueError):
        build_encoder("scratch_cnn", widths=[8, 16])
    with pytest.raises(ValueError):
        build_encoder("scratch_cnn", block_type="nope")
    with pytest.raises(KeyError):
        build_encoder("does_not_exist")


def test_encoder_separate_from_head():
    model = build_classifier("scratch_cnn", {"widths": [8, 16, 16, 32, 32]}, 10)
    enc_ids = {id(p) for p in model.encoder.parameters()}
    head_ids = {id(p) for p in model.head.parameters()}
    assert enc_ids and head_ids and not enc_ids & head_ids
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 10)
    assert model.gradcam_layer is model.encoder.stages[-1]


def test_random_init_is_seed_dependent():
    torch.manual_seed(0); a = build_encoder("scratch_cnn")
    torch.manual_seed(1); b = build_encoder("scratch_cnn")
    assert not torch.equal(a.stem[0][0].weight, b.stem[0][0].weight)


def test_encoder_save_load_roundtrip(tmp_path):
    params = {"widths": [8, 16, 16, 32, 32], "block_type": "plain"}
    model = build_classifier("scratch_cnn", params, 5).eval()
    save_encoder(model, tmp_path / "enc.pt", meta={"mean": [0.5] * 3})
    enc, meta = load_encoder(tmp_path / "enc.pt", freeze=True)
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(enc(x), model.encoder(x), atol=1e-6)
    assert meta["mean"] == [0.5] * 3
    assert all(not p.requires_grad for p in enc.parameters())


def test_summary_text():
    model = build_classifier("scratch_cnn", {}, 200)
    text = describe_classifier(model)
    assert "stage5" in text and f"{count_parameters(model):,}" in text


def test_registry_contains_scratch():
    assert "scratch_cnn" in ENCODER_REGISTRY


def test_load_encoder_adapts_to_grayscale(tmp_path):
    model = build_classifier("scratch_cnn", {"widths": [8, 16, 16, 32, 32]}, 5).eval()
    save_encoder(model, tmp_path / "enc.pt")
    enc1, _ = load_encoder(tmp_path / "enc.pt", in_channels=1)
    enc1.eval()
    gray = torch.randn(1, 1, 64, 64)
    # one grey channel through the adapted encoder == grey repeated on RGB
    assert torch.allclose(enc1(gray), model.encoder(gray.repeat(1, 3, 1, 1)), atol=1e-4)
    with pytest.raises(ValueError):
        load_encoder(tmp_path / "enc.pt", in_channels=2)
