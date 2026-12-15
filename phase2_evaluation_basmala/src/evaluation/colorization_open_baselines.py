"""OPTIONAL open-source reference: Zhang et al. colorizers (ECCV16 / SIGGRAPH17).

Setup (on a machine with internet)::

    git clone https://github.com/richzhang/colorization.git
    pip install scikit-image          # needed by colorizers.util

then pass ``--zhang-repo <path to the clone>`` to the evaluation command.
BSD 2-Clause licence; pretrained weights download on first use.

Fairness: the network receives the SAME 224x224 grey input as our models
(grey RGB -> Lab lightness). It was trained on ~1.3M ImageNet photos, keeps the
input lightness exactly and predicts only (a, b), so this is a reference point,
not an equal-data comparison.
"""

from __future__ import annotations

import sys

import numpy as np


def make_zhang_predictor(repo_path: str, variant: str = "eccv16"):
    sys.path.insert(0, str(repo_path))
    import colorizers
    from colorizers.util import postprocess_tens, preprocess_img
    import torch

    net = {"eccv16": colorizers.eccv16, "siggraph17": colorizers.siggraph17}[variant](pretrained=True).eval()

    def predict(batch):
        outs = []
        for g in batch["gray"]:
            rgb = (np.repeat(g[..., None], 3, axis=-1) * 255).round().astype(np.uint8)
            l_orig, l_rs = preprocess_img(rgb, HW=(256, 256))
            with torch.inference_mode():
                ab = net(l_rs).cpu()
            outs.append(postprocess_tens(l_orig, ab))
        return np.stack(outs)
    return predict
