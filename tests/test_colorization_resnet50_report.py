"""Offline full-series checks with synthetic validation evidence."""
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import colorization_resnet50_report as report
from src.evaluation.colorization_resnet50_comparison import VERSIONS, full_inputs, paired_vs_v1
from src.training.colorization_resnet50 import config_for, pre, v1


@pytest.mark.parametrize("version", VERSIONS)
def test_common_full_recipe(version):
    cfg = v1.resolve_config("full") if version == "v1" else config_for(version, "full")
    assert (cfg["batch_size"], cfg["epochs"], cfg["subset"]) == (8, 15, None)
    assert (cfg["size"], cfg["decoder_width"], cfg["seed"]) == (224, 128, 42)
    assert cfg["frozen"] == (version != "v3")


def test_reject_different_full_batch(tmp_path, monkeypatch):
    base = tmp_path / "series"
    monkeypatch.setattr(pre, "OUTPUT", base)
    paths = {v: base / v / "full" / "run" for v in VERSIONS}
    path = paths["v1"]
    path.mkdir(parents=True)
    (path / "history.csv").touch()
    (path / "best.pt").touch()
    manifest = dict(status="complete", experiment=pre.EXPERIMENT,
                    provenance=dict(config=v1.resolve_config("full", 4)))
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incompatible"):
        full_inputs(paths)


def test_signed_paired_wins_ties_and_bootstrap():
    ids = pre.verify_split(pre.ROOT / pre.SPLIT)[1]
    rows = {v: [dict(image_index=i, gray_mae=.2, gray_mse=.04, target_channel_range=.1,
                     model_mae=.1) for i in ids] for v in VERSIONS}
    for i in range(600):
        rows["v2"][i]["model_mae"] = .08 if i < 500 else .12
    result = paired_vs_v1(rows)
    assert result == paired_vs_v1(rows)
    v2 = result[0]
    assert (v2["wins_vs_v1"], v2["ties"], v2["losses_vs_v1"]) == (500, 200, 100)
    assert v2["mean_delta_mae"] == pytest.approx(-.01)
    assert v2["low"] < -.01 < v2["high"] < 0
    rows["v4"][0]["target_channel_range"] = .25
    with pytest.raises(ValueError, match="Reference mismatch"):
        paired_vs_v1(rows)


def test_read_history_first_minimum_and_derived_v1_loss(tmp_path):
    frame = pd.DataFrame(dict(epoch=range(1, 16), train_mae=.11, train_mse=.03,
                              val_mae=[.15, .12, .12] + [.13] * 12, val_mse=.04))
    path = tmp_path / "history.csv"
    frame.to_csv(path, index=False)
    history = report.read_history(tmp_path, "v1")
    assert history.val_mae.idxmin() == 2
    assert history.loc[2, "val_loss"] == pytest.approx(.128)
    frame.iloc[:14].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        report.read_history(tmp_path, "v1")
    frame.loc[8, "val_mae"] = np.inf
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="non-finite"):
        report.read_history(tmp_path, "v1")


def test_historical_comparison_aligns_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "HISTORICAL", tmp_path)
    past = pd.DataFrame(dict(version=["V4", "V2", "V1", "V3"], RGB_MAE=[.1, .2, .3, .4],
                             pooled_PSNR_dB=20., pred_channel_range=.08))
    past.to_csv(tmp_path / "all_versions_validation_metrics.csv", index=False)
    result = report.historical_changes([dict(version=v, rgb_mae=.15, pooled_psnr_db=19.,
                                             channel_range=.1, train_batch=8) for v in VERSIONS])
    assert result.loc["v4", "mae_change_pct"] == pytest.approx(50)
    assert result.loc["v1", "mae_change_pct"] == pytest.approx(-50)
    assert result.loc["v3", "absolute_mae_difference"] == pytest.approx(.25)
    assert result.loc["v3", "delta_db"] == -1
    assert result.batch18.tolist() == [8, 8, 4, 4]
