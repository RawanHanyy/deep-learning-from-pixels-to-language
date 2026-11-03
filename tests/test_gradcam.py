"""Offline Grad-CAM correctness and compatibility checks; no trained results."""
import pytest
import torch
from torch import nn

from src.visualization.gradcam import GradCAM


class KnownClassifier(nn.Module):
    """The two scores depend on separate image channels with known maps."""
    def __init__(self):
        super().__init__()
        self.gradcam_layer = nn.Conv2d(2, 2, 1, bias=False)
        with torch.no_grad():
            self.gradcam_layer.weight.copy_(torch.eye(2).view(2, 2, 1, 1))

    def forward(self, x):
        return self.gradcam_layer(x).mean((2, 3))


def test_known_class_specific_maps_and_frozen_input():
    model = KnownClassifier()
    model.requires_grad_(False)
    image = torch.tensor([[[[0., 2.], [0., 0.]], [[0., 0.], [4., 0.]]]])
    with torch.no_grad():
        first, logits = GradCAM(model)(image, 0)
        second, _ = GradCAM(model)(image, 1)
        predicted, _ = GradCAM(model)(image)
    assert torch.equal(first, torch.tensor([[[0., 1.], [0., 0.]]]))
    assert torch.equal(second, torch.tensor([[[0., 0.], [1., 0.]]]))
    assert torch.equal(predicted, second)
    assert torch.equal(logits, torch.tensor([[0.5, 1.]]))
    assert not first.requires_grad and not logits.requires_grad
    assert image.grad is None and not image.requires_grad


def test_zero_maps_and_state_preservation():
    model = KnownClassifier().train()
    model.gradcam_layer.eval()  # Mixed module modes must survive a call.
    parameter = model.gradcam_layer.weight
    parameter.grad = torch.ones_like(parameter)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    hooks = len(model.gradcam_layer._forward_hooks)
    maps, _ = GradCAM(model)(torch.zeros(2, 2, 3, 3), [0, 1])
    assert torch.equal(maps, torch.zeros(2, 3, 3))
    assert model.training and not model.gradcam_layer.training
    assert torch.equal(parameter.grad, torch.ones_like(parameter))
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert len(model.gradcam_layer._forward_hooks) == hooks


@pytest.mark.parametrize("target", [-1, 2, [0, 1], 0.5, True])
def test_invalid_targets_clean_up_hooks(target):
    model = KnownClassifier().train()
    hooks = len(model.gradcam_layer._forward_hooks)
    with pytest.raises(ValueError):
        GradCAM(model)(torch.ones(1, 2, 3, 3), target)
    assert model.training
    assert len(model.gradcam_layer._forward_hooks) == hooks


@pytest.mark.parametrize("name,frozen", [("scratch_cnn", False), ("resnet18", False),
                                         ("resnet18", True), ("resnet50", False),
                                         ("resnet50", True)])
def test_project_architectures(name, frozen):
    from src.models import build_classifier
    params = ({"widths": [4, 8, 8, 16, 16], "blocks": [1, 1, 1, 1, 1]}
              if name == "scratch_cnn" else {"pretrained": False, "freeze_backbone": frozen})
    model = build_classifier(name, params, 3).eval()
    image = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        expected = model(image)
    cam = GradCAM(model)
    for _ in range(2):
        maps, logits = cam(image)
        assert maps.shape == (1, 64, 64)
        assert torch.isfinite(maps).all() and maps.min() >= 0 and maps.max() <= 1
        assert torch.allclose(logits, expected)
    assert all(p.grad is None for p in model.parameters())
    assert len(model.gradcam_layer._forward_hooks) == 0


def test_inference_mode_has_clear_error():
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference_mode"):
        GradCAM(KnownClassifier())(torch.ones(1, 2, 3, 3))
