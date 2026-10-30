"""Abstract interface shared by every visual encoder in the project.

Classification (Task 1.2), colorization (Task 2.1) and captioning (Task 2.2)
all consume the *same* encoder, so they must only depend on this interface and
never on a concrete architecture. A pretrained encoder written by a teammate
only has to subclass ``BaseEncoder`` and register itself (see ``registry.py``)
to be a drop-in replacement for the from-scratch CNN.
"""

from abc import ABC, abstractmethod
from typing import List, Sequence

import torch
from torch import nn


class BaseEncoder(nn.Module, ABC):
    """A CNN that maps an image to spatial feature maps and a pooled vector."""

    @property
    @abstractmethod
    def stage_channels(self) -> Sequence[int]:
        """Number of channels produced by each stage (shallow -> deep)."""

    @property
    @abstractmethod
    def gradcam_layer(self) -> nn.Module:
        """Module whose output Grad-CAM should hook (last conv feature map)."""

    @abstractmethod
    def forward_stages(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return the feature map of every stage.

        The intermediate maps are what a U-Net style colorization decoder uses
        as skip connections.
        """

    @property
    def feature_dim(self) -> int:
        """Size of the pooled vector returned by ``forward``."""
        return int(self.stage_channels[-1])

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Last spatial feature map, shape (B, C, H/32, W/32).

        This is the representation a caption decoder attends over.
        """
        return self.forward_stages(x)[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Global-average-pooled feature vector, shape (B, feature_dim)."""
        return self.forward_features(x).mean(dim=(2, 3))