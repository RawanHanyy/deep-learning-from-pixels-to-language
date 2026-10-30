"""ImageNet-pretrained ResNet encoders compatible with the shared BaseEncoder.

The same encoder supplies global pooled features for classification and spatial
feature maps for downstream colorization and captioning.
"""
from typing import List, Sequence

import torch
from torch import nn
from torchvision.models import (
    ResNet18_Weights, ResNet50_Weights, resnet18, resnet50,
)

from src.models.base import BaseEncoder
from src.models.registry import register_encoder


class PretrainedResNetEncoder(BaseEncoder):
    def __init__(self, architecture: str = "resnet18", pretrained: bool = True,
                 freeze_backbone: bool = False, in_channels: int = 3):
        super().__init__()
        if architecture not in {"resnet18", "resnet50"}:
            raise ValueError("Supported architectures: resnet18, resnet50")
        if in_channels not in {1, 3}:
            raise ValueError("in_channels must be 1 or 3")
        weights = {
            "resnet18": ResNet18_Weights.DEFAULT,
            "resnet50": ResNet50_Weights.DEFAULT,
        }[architecture] if pretrained else None
        network = (resnet18 if architecture == "resnet18" else resnet50)(weights=weights)
        self.architecture = architecture
        self.freeze_backbone = freeze_backbone
        self._stage_channels = (64, 64, 128, 256, 512) if architecture == "resnet18" else (64, 256, 512, 1024, 2048)
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu)
        self.maxpool = network.maxpool
        self.layer1, self.layer2 = network.layer1, network.layer2
        self.layer3, self.layer4 = network.layer3, network.layer4
        if in_channels == 1:
            old = self.stem[0]
            adapted = nn.Conv2d(1, old.out_channels, old.kernel_size,
                                stride=old.stride, padding=old.padding, bias=False)
            with torch.no_grad():
                adapted.weight.copy_(old.weight.sum(dim=1, keepdim=True))
            self.stem[0] = adapted
        if freeze_backbone:
            for p in self.parameters():
                p.requires_grad = False
            self.eval()

    @property
    def stage_channels(self) -> Sequence[int]:
        return self._stage_channels

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.layer4

    def forward_stages(self, x: torch.Tensor) -> List[torch.Tensor]:
        x0 = self.stem(x)
        x = self.maxpool(x0)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return [x0, x1, x2, x3, x4]

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            # Frozen BatchNorm must not update its running statistics.
            super().train(False)
        return self


@register_encoder("resnet18")
class ResNet18Encoder(PretrainedResNetEncoder):
    def __init__(self, pretrained: bool = True, freeze_backbone: bool = False,
                 in_channels: int = 3):
        super().__init__("resnet18", pretrained, freeze_backbone, in_channels)


@register_encoder("resnet50")
class ResNet50Encoder(PretrainedResNetEncoder):
    def __init__(self, pretrained: bool = True, freeze_backbone: bool = False,
                 in_channels: int = 3):
        super().__init__("resnet50", pretrained, freeze_backbone, in_channels)
