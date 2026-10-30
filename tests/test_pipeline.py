import json

import numpy as np
import pytest
import torch

for _m in ("src.data.image_processing", "src.data.caption_processing"):
    pytest.importorskip(_m, reason=f"{_m} (teammate 1) is missing - see scripts/check_data_contract.py")

from src.training.config import load_config, apply_overrides
from src.training.loaders import (build_classification_data,
                                  make_stratified_split, collate_classification)
from src.training.classification import run_classification
from src.models import load_classifier


def _cfg(tmp_path, **over):
    sets = [
        f"output_dir={tmp_path / 'runs'}",
        f"data.cache_dir={tmp_path / 'splits'}",
        "data.image_size=64", "data.batch_size=8", "data.num_workers=0",
        "data.val_fraction=0.25",
        "model.encoder_params={widths: [8,16,16,32,32], blocks: [1,1,1,1,1]}",
        "train.epochs=3", "train.warmup_epochs=1", "train.amp=false",
        "train.device=cpu", "tracking.backend=none",
    ] + [f"{k}={v}" for k, v in over.items()]
    return load_config(None, sets)


def test_config_overrides_and_typos():
    cfg = load_config(None, ["train.lr=0.5", "model.encoder_params={widths: [1,2,3,4,5]}"])
    assert cfg.train.lr == 0.5 and cfg.model.encoder_params["widths"][0] == 1
    with pytest.raises(ValueError):
        load_config(None, ["train.learing_rate=1"])
    with pytest.raises(ValueError):
        load_config(None, ["data.augmentation=wild"])


def test_stratified_split_is_disjoint_and_balanced():
    labels = np.repeat(np.arange(5), 20)
    tr, va = make_stratified_split(labels, 0.2, seed=1)
    assert not set(tr) & set(va) and len(tr) + len(va) == 100
    assert all((labels[va] == c).sum() == 4 for c in range(5))
    assert (tr, va) == make_stratified_split(labels, 0.2, seed=1)  # deterministic


def test_data_loaders(tmp_path, fake_train, fake_test):
    cfg = _cfg(tmp_path)
    data = build_classification_data(cfg.data, fake_train, fake_test)
    batch = next(iter(data.train_loader))
    assert batch["image"].shape[1:] == (3, 64, 64)
    assert batch["label"].dtype == torch.long
    assert data.num_classes == 4
    assert data.sizes["train"] + data.sizes["val"] == len(fake_train)
    assert data.sizes["test"] == len(fake_test)
    # normalised with train statistics -> roughly zero mean
    assert abs(batch["image"].mean().item()) < 3
    assert len(data.mean) == 3 and (tmp_path / "splits").exists()


def test_no_leak_between_splits(tmp_path, fake_train, fake_test):
    data = build_classification_data(_cfg(tmp_path).data, fake_train, fake_test)
    tr = set(data.train_loader.dataset.image_indices)
    va = set(data.val_loader.dataset.image_indices)
    assert not tr & va


@pytest.mark.parametrize("aug", ["default", "conservative", "none"])
def test_augmentation_modes(tmp_path, fake_train, fake_test, aug):
    cfg = _cfg(tmp_path, **{"data.augmentation": aug})
    data = build_classification_data(cfg.data, fake_train, fake_test)
    assert next(iter(data.train_loader))["image"].shape[0] > 0


def test_train_resume_and_artifacts(tmp_path, fake_train, fake_test):
    cfg = _cfg(tmp_path)
    res = run_classification(cfg, hf_train=fake_train, hf_test=fake_test)
    run = tmp_path / "runs" / "scratch_cnn"
    for f in ["best.pt", "last.pt", "encoder_best.pt", "history.json", "curves.png",
              "config.yaml", "summary.json", "model_summary.txt",
              "predictions_val.npz", "predictions_test.npz"]:
        assert (run / f).exists(), f
    hist = json.loads((run / "history.json").read_text())
    assert len(hist) == 3 and all(np.isfinite(h["train_loss"]) for h in hist)
    assert 0 <= res["test_acc"] <= 1
    model, ckpt = load_classifier(run / "best.pt")
    assert ckpt["class_names"] and ckpt["image_size"] == 64

    # a second (non-resume) run must not overwrite the first
    run_classification(cfg, hf_train=fake_train, hf_test=fake_test)
    assert (tmp_path / "runs" / "scratch_cnn_2").exists()

    # resume with a larger epoch budget continues from epoch 3
    cfg2 = _cfg(tmp_path, **{"train.epochs": 5})
    run_classification(cfg2, resume=True, hf_train=fake_train, hf_test=fake_test)
    hist = json.loads((run / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [0, 1, 2, 3, 4]


def test_model_actually_learns(tmp_path, fake_train, fake_test):
    # classes differ by colour, so even a tiny CNN must beat chance (25%).
    cfg = _cfg(tmp_path, **{"train.epochs": 12, "train.lr": 0.005,
                            "data.augmentation": "none", "train.label_smoothing": 0.0})
    res = run_classification(cfg, hf_train=fake_train, hf_test=fake_test)
    assert res["val_acc"] > 0.5 and res["final_train_acc"] > 0.5


def test_cli_parser():
    from src.cli import build_parser
    args = build_parser().parse_args(
        ["train", "--task", "classification", "--config", "x.yaml",
         "--set", "train.lr=0.1", "data.batch_size=8"])
    assert args.set == ["train.lr=0.1", "data.batch_size=8"]


def test_search_grid_and_random(tmp_path, fake_train, fake_test):
    from src.training.search import run_search, sample_points
    cfg = _cfg(tmp_path, **{"train.epochs": 1})
    space = {"train.lr": [0.001, 0.003], "model.head_dropout": [0.1, 0.5]}
    assert len(sample_points(space, "grid", 0, 0)) == 4
    grid = run_search(cfg, space, "grid", prefix="t", hf_train=fake_train, hf_test=fake_test)
    assert len(grid) == 4 and (tmp_path / "runs" / "t_grid.csv").exists()
    rnd = run_search(cfg, {"train.lr": {"loguniform": [1e-4, 1e-2]}}, "random",
                     trials=2, prefix="t", hf_train=fake_train, hf_test=fake_test)
    assert len(rnd) == 2 and rnd["train.lr"].between(1e-4, 1e-2).all()
    # same seed -> same random points
    assert sample_points({"a": {"uniform": [0, 1]}}, "random", 3, 7) == \
        sample_points({"a": {"uniform": [0, 1]}}, "random", 3, 7)


def test_yaml_reads_scientific_notation_as_float(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("train: {lr: 1e-5, weight_decay: 5e-2}\n")
    cfg = load_config(f, ["train.min_lr_ratio=1e-3"])
    assert cfg.train.lr == 1e-5 and cfg.train.weight_decay == 0.05
    assert cfg.train.min_lr_ratio == 1e-3
    assert isinstance(cfg.train.lr, float)


def test_macro_metrics_known_values():
    from src.evaluation.metrics import confusion_matrix, macro_precision_recall_f1
    labels = [0, 0, 1, 1, 2, 2]
    preds = [0, 1, 1, 1, 2, 0]
    cm = confusion_matrix(labels, preds, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    m = macro_precision_recall_f1(labels, preds, 3)
    # precision: 1/2, 2/3, 1/1 ; recall: 1/2, 1, 1/2
    assert abs(m["macro_precision"] - (0.5 + 2 / 3 + 1) / 3) < 1e-9
    assert abs(m["macro_recall"] - (0.5 + 1 + 0.5) / 3) < 1e-9
    f1 = [0.5, 0.8, 2 * 1 * 0.5 / 1.5]
    assert abs(m["macro_f1"] - sum(f1) / 3) < 1e-9


def test_summary_contains_macro_metrics_and_search_skips_test(tmp_path, fake_train, fake_test):
    from src.training.search import run_search
    cfg = _cfg(tmp_path, **{"train.epochs": 1})
    res = run_classification(cfg, hf_train=fake_train, hf_test=fake_test)
    for k in ("val_macro_f1", "val_macro_precision", "val_macro_recall",
              "test_macro_f1", "test_acc"):
        assert k in res
    table = run_search(cfg, {"train.lr": [1e-3, 3e-3]}, "grid", prefix="nl",
                       hf_train=fake_train, hf_test=fake_test)
    # the grid used the float 1e-3 directly (no string round-trip) ...
    assert table["train.lr"].tolist() in ([0.003, 0.001], [0.001, 0.003])
    # ... and tuning runs never touched the test split
    summary = json.loads((tmp_path / "runs" / "nl_grid_00" / "summary.json").read_text())
    assert "test_acc" not in summary


def test_compare_searches(tmp_path):
    import pandas as pd
    from src.training.search import compare_searches
    pd.DataFrame({"trial": [0, 1, 2], "train.lr": [1, 2, 3], "val_acc": [.1, .3, .2],
                  "minutes": [1, 1, 1]}).to_csv(tmp_path / "g.csv", index=False)
    pd.DataFrame({"trial": [0, 1], "train.lr": [4, 5], "val_acc": [.35, .2],
                  "minutes": [2, 2]}).to_csv(tmp_path / "r.csv", index=False)
    out = compare_searches(tmp_path / "g.csv", tmp_path / "r.csv").set_index("method")
    assert out.loc["grid", "trials"] == 3 and out.loc["grid", "best_val_acc"] == .3
    assert out.loc["grid", "first_trial_reaching_best"] == 2
    assert out.loc["random", "best_val_acc"] == .35 and out.loc["random", "total_minutes"] == 4
