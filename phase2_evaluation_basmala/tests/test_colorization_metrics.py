"""Colorization metrics: invariants and cross-checks against scikit-image."""
import numpy as np
import pytest

from src.evaluation import colorization_benchmark as cb
from src.evaluation.colorization_metrics import (
    ChromaBaselines, colorfulness, gray_baseline, lab_to_rgb, paired_comparison,
    per_image_metrics, rgb_to_lab, summarize_metrics,
)


def _images(seed=0, n=4, size=32):
    return np.random.default_rng(seed).random((n, size, size, 3))


def test_perfect_prediction():
    x = _images()
    m = per_image_metrics(x, x)
    assert np.allclose(m["mse"], 0) and np.allclose(m["ssim"], 1)
    assert np.allclose(m["ab_rmse"], 0) and np.allclose(m["colorfulness_gap"], 0)


def test_grey_has_zero_colorfulness_and_loses_to_truth():
    x = _images()
    g = gray_baseline(x.mean(-1))
    assert np.allclose(colorfulness(g), 0)
    assert (per_image_metrics(g, x)["ab_rmse"] > 0).all()


def test_lab_round_trip():
    x = _images()
    assert np.abs(lab_to_rgb(rgb_to_lab(x)) - x).max() < 1e-3


def test_matches_skimage():
    sk = pytest.importorskip("skimage")
    from skimage.color import rgb2lab
    from skimage.metrics import structural_similarity as ssim
    a, b = _images(0, 3, 48), _images(1, 3, 48)
    assert np.abs(rgb_to_lab(a) - rgb2lab(a)).max() < 0.05
    ref = [ssim(a[i], b[i], data_range=1, channel_axis=-1, gaussian_weights=True,
                sigma=1.5, use_sample_covariance=False) for i in range(3)]
    assert per_image_metrics(b, a)["ssim"] == pytest.approx(ref, abs=1e-6)


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        per_image_metrics(_images(n=2), _images(n=3))


def test_chroma_baselines_learn_the_training_colour():
    red = np.zeros((6, 16, 16, 3)); red[..., 0] = 0.8
    base = ChromaBaselines().fit(red)
    out = base.predict_mean_ab(gray_baseline(np.full((2, 16, 16), 0.5)))
    assert out[..., 0].mean() > out[..., 2].mean()      # reddish, not grey


def test_paired_comparison_direction():
    good = {"mae": np.full(50, 0.1)}
    bad = {"mae": np.full(50, 0.2) + np.linspace(0, 0.01, 50)}
    r = paired_comparison(good, bad, "mae", lower_is_better=True, n_boot=200)
    assert r["mean_gain_of_a"] > 0 and r["significant"] and r["a_wins_fraction"] == 1.0


def _batches(n_batches=3, b=4, size=32):
    rng = np.random.default_rng(3)
    for k in range(n_batches):
        target = rng.random((b, size, size, 3))
        yield {"gray": target.mean(-1), "target": target, "index": np.arange(k * b, (k + 1) * b)}


def test_evaluate_systems_and_failures_are_deterministic():
    preds = {"oracle": lambda b: b["target"], "grey": lambda b: gray_baseline(b["gray"])}
    r1 = cb.evaluate_systems(_batches(), preds)
    r2 = cb.evaluate_systems(_batches(), preds)
    assert np.allclose(r1["systems"]["oracle"]["mae"], 0)
    assert (r1["systems"]["grey"]["mae"] > 0).all()
    f1 = cb.choose_failures(r1["index"], r1["systems"]["grey"], 2)
    f2 = cb.choose_failures(r2["index"], r2["systems"]["grey"], 2)
    assert f1 == f2 and len({i for _, i in f1}) == len(f1)


def test_summaries_have_intervals():
    r = cb.evaluate_systems(_batches(), {"grey": lambda b: gray_baseline(b["gray"])})
    s = summarize_metrics(r["systems"]["grey"], n_boot=100)
    assert s["mae"]["ci_low"] <= s["mae"]["mean"] <= s["mae"]["ci_high"]
