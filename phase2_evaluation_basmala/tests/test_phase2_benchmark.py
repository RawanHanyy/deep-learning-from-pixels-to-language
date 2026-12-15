"""End-to-end checks of the benchmark drivers on synthetic data (no downloads)."""
import json
import random

import numpy as np
import pytest

from src.evaluation import caption_benchmark as cap
from src.evaluation import colorization_benchmark as col
from src.evaluation.colorization_metrics import gray_baseline
from src.evaluation.phase2_report import build_report

WORDS = "this bird has a yellow breast black wing white belly and short beak red crown".split()


def _caption(rng):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 12)))


@pytest.fixture
def caption_files(tmp_path):
    rng = random.Random(0)
    refs = {str(i): [_caption(rng) for _ in range(10)] for i in range(40)}
    def dump(name, fn):
        p = tmp_path / name
        p.write_text(json.dumps({i: {"prediction": fn(i), "references": r, "image_index": int(i)}
                                 for i, r in refs.items()}))
        return p
    return refs, dump("a.json", lambda i: refs[i][0]), dump("b.json", lambda i: _caption(rng))


def test_caption_benchmark_outputs_and_report(tmp_path, caption_files):
    refs, a, b = caption_files
    train = [[_caption(random.Random(i)) for _ in range(5)] for i in range(30)]
    out = tmp_path / "cap"
    summary = cap.run_caption_benchmark({"matching": a, "random": b}, out, train_captions=train, n_boot=100)
    for name in ("caption_summary.json", "caption_results.csv", "caption_failures.json",
                 "caption_metrics.png", "caption_attributes.png", "caption_cider_hist.png"):
        assert (out / name).is_file()
    assert summary["systems"]["matching"]["corpus"]["cider_d"] > summary["systems"]["random"]["corpus"]["cider_d"]
    assert "baseline: one generic caption" in summary["systems"]
    md = build_report(str(out), None, str(tmp_path / "report.md")).read_text()
    assert "CIDEr-D" in md and "Chen et al." in md


def test_caption_benchmark_rejects_unequal_image_sets(tmp_path, caption_files):
    _, a, b = caption_files
    data = json.loads(b.read_text())
    data.pop("0")
    b.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        cap.run_caption_benchmark({"a": a, "b": b}, tmp_path / "o", n_boot=50)


def test_retrieval_baseline_returns_neighbour_caption():
    feats = np.eye(3)
    caps = [["red bird"], ["blue bird"], ["green bird"]]
    out = cap.retrieval_baseline(feats, caps, np.array([[0.1, 0.9, 0.0]]), ["q"])
    assert out == {"q": "blue bird"}


def test_colorization_core_pipeline_writes_everything(tmp_path):
    def batches():
        rng = np.random.default_rng(0)
        for k in range(3):
            t = rng.random((4, 32, 32, 3))
            yield {"gray": t.mean(-1), "target": t, "index": np.arange(4 * k, 4 * k + 4)}
    preds = {"model": lambda b: np.clip(gray_baseline(b["gray"]) * 0.5 + b["target"] * 0.5, 0, 1),
             "baseline: grey": lambda b: gray_baseline(b["gray"])}
    result = col.evaluate_systems(batches(), preds)
    summary = col.summarize(result, "model", ["baseline: grey"], n_boot=100)
    summary.update({"split": "val", "reference_model": "model", "notes": []})
    col.write_tables(result, summary, tmp_path)
    col.plot_metric_bars(summary, tmp_path / "m.png")
    col.plot_vs_baseline(result, "model", "baseline: grey", tmp_path / "v.png")
    assert summary["paired_vs"]["model"]["baseline: grey"]["ab_rmse"]["mean_gain_of_a"] > 0
    assert (tmp_path / "colorization_results.csv").is_file() and (tmp_path / "m.png").is_file()
    (tmp_path / "colorization_summary.json").write_text(json.dumps(summary))
    assert "ab RMSE" in build_report(None, str(tmp_path), str(tmp_path / "r.md")).read_text()
