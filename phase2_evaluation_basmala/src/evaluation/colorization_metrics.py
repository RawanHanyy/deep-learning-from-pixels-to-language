"""Colorization metrics on numpy arrays (no torch needed).

All images are float arrays in [0, 1] with shape (B, H, W, 3), RGB.

Per-image metrics: MAE, MSE, PSNR, SSIM (Gaussian window, as in Wang et al.),
CIELab ab-RMSE and Delta-E76 (colour error independent of lightness),
Hasler-Suesstrunk colorfulness and its gap to the target.

Also fits two cheap non-deep baselines from training images only:
global mean chroma and lightness-conditional mean chroma.
"""

from __future__ import annotations

import numpy as np

_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])  # D65, as scikit-image


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    lin = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = lin @ _M.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f > 0.2068966, f ** 3, (f - 16.0 / 116.0) / 7.787) * _WHITE
    lin = xyz @ np.linalg.inv(_M).T
    lin = np.clip(lin, 0.0, 1.0)
    rgb = np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin)
    return np.clip(rgb, 0.0, 1.0)


def psnr_from_mse(mse) -> np.ndarray:
    return -10.0 * np.log10(np.maximum(np.asarray(mse, dtype=np.float64), 1e-12))


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    ax = np.arange(size) - (size - 1) / 2.0
    k = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _filter_valid(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Separable 'valid' Gaussian filtering over the two spatial axes of
    (B, H, W) arrays."""
    n = len(k)
    out = sum(k[i] * img[:, i:img.shape[1] - n + 1 + i, :] for i in range(n))
    return sum(k[j] * out[:, :, j:out.shape[2] - n + 1 + j] for j in range(n))


def ssim_per_image(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Mean SSIM over RGB channels (window 11, sigma 1.5, data range 1)."""
    k = _gaussian_window()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    values = []
    for ch in range(3):
        x = pred[..., ch].astype(np.float64)
        y = target[..., ch].astype(np.float64)
        mx, my = _filter_valid(x, k), _filter_valid(y, k)
        sxx = _filter_valid(x * x, k) - mx * mx
        syy = _filter_valid(y * y, k) - my * my
        sxy = _filter_valid(x * y, k) - mx * my
        s = ((2 * mx * my + c1) * (2 * sxy + c2)
             / ((mx * mx + my * my + c1) * (sxx + syy + c2)))
        values.append(s.mean(axis=(1, 2)))
    return np.mean(values, axis=0)


def colorfulness(rgb: np.ndarray) -> np.ndarray:
    """Hasler & Suesstrunk (2003) colorfulness, one value per image."""
    x = np.clip(rgb, 0, 1) * 255.0
    rg = x[..., 0] - x[..., 1]
    yb = 0.5 * (x[..., 0] + x[..., 1]) - x[..., 2]
    sd = np.sqrt(rg.std(axis=(1, 2)) ** 2 + yb.std(axis=(1, 2)) ** 2)
    mu = np.sqrt(rg.mean(axis=(1, 2)) ** 2 + yb.mean(axis=(1, 2)) ** 2)
    return sd + 0.3 * mu


def mean_hue_error_deg(pred_lab: np.ndarray, target_lab: np.ndarray) -> np.ndarray:
    """Angle between the mean (a, b) vectors; 0 when either is neutral."""
    p = pred_lab[..., 1:].mean(axis=(1, 2))
    t = target_lab[..., 1:].mean(axis=(1, 2))
    diff = np.degrees(np.abs(np.arctan2(p[:, 1], p[:, 0])
                             - np.arctan2(t[:, 1], t[:, 0])))
    diff = np.where(diff > 180, 360 - diff, diff)
    weak = (np.linalg.norm(p, axis=1) < 1.0) | (np.linalg.norm(t, axis=1) < 1.0)
    return np.where(weak, 0.0, diff)


def per_image_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """Metric arrays of length B for a batch of (pred, target) images."""
    pred = np.clip(np.asarray(pred, dtype=np.float64), 0, 1)
    target = np.clip(np.asarray(target, dtype=np.float64), 0, 1)
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[-1] != 3:
        raise ValueError(f"expected matching (B,H,W,3), got {pred.shape} {target.shape}")
    err = pred - target
    mse = (err ** 2).mean(axis=(1, 2, 3))
    pl, tl = rgb_to_lab(pred), rgb_to_lab(target)
    ab = pl[..., 1:] - tl[..., 1:]
    cp, ct = colorfulness(pred), colorfulness(target)
    return {
        "mae": np.abs(err).mean(axis=(1, 2, 3)),
        "mse": mse,
        "psnr": psnr_from_mse(mse),
        "ssim": ssim_per_image(pred, target),
        "ab_rmse": np.sqrt((ab ** 2).sum(axis=-1).mean(axis=(1, 2))),
        "delta_e76": np.sqrt(((pl - tl) ** 2).sum(axis=-1)).mean(axis=(1, 2)),
        "colorfulness": cp,
        "target_colorfulness": ct,
        "colorfulness_gap": np.abs(cp - ct),
        "hue_error_deg": mean_hue_error_deg(pl, tl),
    }


# ---------------------------------------------------- non-learned baselines
def gray_baseline(gray: np.ndarray) -> np.ndarray:
    """(B,H,W) or (B,H,W,1) luminance -> (B,H,W,3) grey RGB."""
    g = gray[..., 0] if gray.ndim == 4 else gray
    return np.repeat(g[..., None], 3, axis=-1)


class ChromaBaselines:
    """Baselines that know nothing about image content.

    * ``mean_ab``    : every pixel gets the training-set mean (a, b)
    * ``lightness_ab``: mean (a, b) per lightness bin (a very small lookup
      table - the best a purely per-pixel statistical model can do)
    Fit on *training* images only; apply to any grey input.
    """

    def __init__(self, n_bins: int = 20):
        self.n_bins = n_bins
        self.mean_ab = np.zeros(2)
        self.table = np.zeros((n_bins, 2))

    def fit(self, rgb_images: np.ndarray) -> "ChromaBaselines":
        lab = rgb_to_lab(rgb_images).reshape(-1, 3)
        self.mean_ab = lab[:, 1:].mean(axis=0)
        bins = np.clip((lab[:, 0] / 100.0 * self.n_bins).astype(int), 0, self.n_bins - 1)
        for b in range(self.n_bins):
            sel = lab[bins == b, 1:]
            self.table[b] = sel.mean(axis=0) if len(sel) else self.mean_ab
        return self

    def _apply(self, gray_rgb: np.ndarray, ab_of_l) -> np.ndarray:
        lab = rgb_to_lab(gray_rgb)
        lab[..., 1:] = ab_of_l(lab[..., 0])
        return lab_to_rgb(lab)

    def predict_mean_ab(self, gray_rgb: np.ndarray) -> np.ndarray:
        return self._apply(gray_rgb, lambda L: np.broadcast_to(
            self.mean_ab, L.shape + (2,)))

    def predict_lightness_ab(self, gray_rgb: np.ndarray) -> np.ndarray:
        def lookup(L):
            idx = np.clip((L / 100.0 * self.n_bins).astype(int), 0, self.n_bins - 1)
            return self.table[idx]
        return self._apply(gray_rgb, lookup)


# --------------------------------------------------------------- statistics
def summarize_metrics(per_image: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean and 95% bootstrap CI for each per-image metric (dict of arrays)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, values in per_image.items():
        v = np.asarray(values, dtype=np.float64)
        idx = rng.integers(0, len(v), size=(n_boot, len(v)))
        means = v[idx].mean(axis=1)
        out[name] = {"mean": float(v.mean()),
                     "ci_low": float(np.quantile(means, 0.025)),
                     "ci_high": float(np.quantile(means, 0.975))}
    out["psnr_pooled"] = {"mean": float(psnr_from_mse(np.mean(per_image["mse"])))}
    return out


def paired_comparison(a: dict, b: dict, metric: str, lower_is_better: bool,
                      n_boot: int = 1000, seed: int = 0) -> dict:
    """Is model ``a`` better than ``b`` on ``metric``? (paired bootstrap)"""
    diff = np.asarray(a[metric]) - np.asarray(b[metric])
    if lower_is_better:
        diff = -diff                       # positive = a better
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
    return {"metric": metric, "mean_gain_of_a": float(diff.mean()),
            "ci_low": lo, "ci_high": hi, "a_wins_fraction": float((diff > 0).mean()),
            "significant": bool(lo > 0 or hi < 0)}
