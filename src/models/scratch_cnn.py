"""CNN encoder trained completely from scratch (random initialisation).

Layout for a 224x224 input (default widths 32-64-128-256-512)::

    stem    3x3 conv s2 + 3x3 conv      -> 32  x 112 x 112
    stage1  blocks, stride 1            -> 32  x 112 x 112
    stage2  blocks, stride 2            -> 64  x  56 x  56
    stage3  blocks, stride 2            -> 128 x  28 x  28
    stage4  blocks, stride 2            -> 256 x  14 x  14
    stage5  blocks, stride 2            -> 512 x   7 x   7
    global average pool                 -> 512

Two block types are available so the report can compare them:

* ``plain``    : conv-BN-ReLU twice (VGG style).
* ``residual`` : ResNet "basic block" with a skip connection.
"""

from typing import List, Sequence

import torch
from torch import nn

from src.models.base import BaseEncoder
from src.models.registry import register_encoder


class ConvBNAct(nn.Sequential):
    """Conv (no bias) -> BatchNorm -> optional ReLU."""

    def __init__(self, in_ch, out_ch, kernel=3, stride=1, act=True):
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel, stride, kernel // 2, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            # Not in-place: keeps Grad-CAM hooks safe.
            layers.append(nn.ReLU(inplace=False))
        super().__init__(*layers)


class PlainBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            ConvBNAct(in_ch, out_ch, 3, stride),
            ConvBNAct(out_ch, out_ch, 3, 1),
        )

    def forward(self, x):
        return self.body(x)


class ResidualBlock(nn.Module):
    """y = ReLU(F(x) + shortcut(x)) with a 1x1 projection when shapes differ."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = ConvBNAct(in_ch, out_ch, 3, stride)
        self.conv2 = ConvBNAct(out_ch, out_ch, 3, 1, act=False)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = ConvBNAct(in_ch, out_ch, 1, stride, act=False)
        else:
            self.shortcut = nn.Identity()
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.shortcut(x))


_BLOCKS = {"plain": PlainBlock, "residual": ResidualBlock}


def _make_stage(block_cls, in_ch, out_ch, num_blocks, stride):
    blocks = [block_cls(in_ch, out_ch, stride)]
    blocks += [block_cls(out_ch, out_ch, 1) for _ in range(num_blocks - 1)]
    return nn.Sequential(*blocks)


@register_encoder("scratch_cnn")
class ScratchCNNEncoder(BaseEncoder):
    """Five-stage CNN encoder with randomly initialised weights.

    Args:
        widths: channels of each of the 5 stages.
        blocks: number of blocks in each stage.
        block_type: ``"plain"`` or ``"residual"``.
        in_channels: 3 for RGB (classification/captioning), 1 for the
            grayscale input of the colorization task.
        dropout2d: channel-dropout probability applied after the two deepest
            stages (regularisation for the small CUB training set).
    """

    NUM_STAGES = 5

    def __init__(
        self,
        widths: Sequence[int] = (32, 64, 128, 256, 512),
        blocks: Sequence[int] = (1, 1, 2, 2, 1),
        block_type: str = "residual",
        in_channels: int = 3,
        dropout2d: float = 0.0,
    ):
        super().__init__()
        widths, blocks = tuple(widths), tuple(blocks)
        if len(widths) != self.NUM_STAGES or len(blocks) != self.NUM_STAGES:
            raise ValueError(
                f"widths and blocks need {self.NUM_STAGES} entries, "
                f"got {len(widths)} and {len(blocks)}"
            )
        if block_type not in _BLOCKS:
            raise ValueError(f"block_type must be one of {sorted(_BLOCKS)}")
        if any(b < 1 for b in blocks):
            raise ValueError("every stage needs at least one block")
        if not 0.0 <= dropout2d < 1.0:
            raise ValueError("dropout2d must be in [0, 1)")

        self._widths = widths
        block_cls = _BLOCKS[block_type]

        self.stem = nn.Sequential(
            ConvBNAct(in_channels, widths[0], 3, stride=2),
            ConvBNAct(widths[0], widths[0], 3, stride=1),
        )
        strides = (1, 2, 2, 2, 2)
        stages, prev = [], widths[0]
        for width, n_blocks, stride in zip(widths, blocks, strides):
            stages.append(_make_stage(block_cls, prev, width, n_blocks, stride))
            prev = width
        self.stages = nn.ModuleList(stages)
        self.drop = nn.Dropout2d(dropout2d) if dropout2d > 0 else nn.Identity()

        self._init_weights()

    # --- BaseEncoder interface -------------------------------------------
    @property
    def stage_channels(self):
        return self._widths

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.stages[-1]

    def forward_stages(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        outputs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i >= self.NUM_STAGES - 2:  # regularise the two deepest stages
                x = self.drop(x)
            outputs.append(x)
        return outputs

    # --- initialisation ---------------------------------------------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Start every residual branch as identity: easier optimisation.
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.zeros_(m.conv2[1].weight)
