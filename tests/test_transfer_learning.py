"""Fast offline compatibility tests; no ImageNet download required."""
import pytest
import torch

from src.models import build_classifier, build_encoder, save_encoder, load_encoder


@pytest.mark.parametrize("name,channels", [("resnet18", [64, 64, 128, 256, 512]),
                                          ("resnet50", [64, 256, 512, 1024, 2048])])
def test_pretrained_encoder_contract(name, channels):
    model = build_encoder(name, pretrained=False).eval()
    with torch.no_grad():
        stages = model.forward_stages(torch.rand(1, 3, 64, 64))
        pooled = model(torch.rand(1, 3, 64, 64))
    assert [s.shape[1] for s in stages] == channels
    assert pooled.shape == (1, channels[-1])
    assert model.gradcam_layer is model.layer4


def test_frozen_backbone_and_head():
    model = build_classifier("resnet18", {"pretrained": False, "freeze_backbone": True}, 200)
    model.train()
    assert not model.encoder.training
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert any(p.requires_grad for p in model.head.parameters())


def test_resnet_encoder_checkpoint_grayscale(tmp_path):
    model = build_classifier("resnet18", {"pretrained": False}, 3).eval()
    path = tmp_path / "encoder.pt"
    save_encoder(model, path)
    grey, _ = load_encoder(path, freeze=True, in_channels=1)
    grey.eval()
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        assert torch.allclose(grey(x), model.encoder(x.repeat(1, 3, 1, 1)), atol=1e-4)
