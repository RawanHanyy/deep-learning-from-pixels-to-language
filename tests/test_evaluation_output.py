"""Check exported CLI metrics against known predictions, without downloading data."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch


@pytest.mark.parametrize("split", ["val", "test"])
def test_evaluate_exports_macro_metrics(tmp_path, monkeypatch, split):
    from src.cli import main
    import src.models
    import src.training.loaders

    # Predictions [0, 0, 1] versus labels [0, 1, 1].
    loader = [{"image": torch.tensor([[4., 0.], [3., 0.], [0., 2.]]),
               "label": torch.tensor([0, 1, 1]),
               "image_index": torch.tensor([7, 9, 12])}]
    checkpoint = {"config": {"data": {}, "train": {"seed": 42}},
                  "class_names": ["bird A", "bird B"]}
    monkeypatch.setattr(src.models, "load_classifier",
                        lambda *args, **kwargs: (torch.nn.Identity(), checkpoint))
    monkeypatch.setattr(src.training.loaders, "build_classification_data",
                        lambda *args, **kwargs: SimpleNamespace(val_loader=loader, test_loader=loader))
    main(["evaluate", "--checkpoint", str(tmp_path / "best.pt"),
          "--split", split, "--device", "cpu"])
    report = json.loads((tmp_path / f"metrics_{split}.json").read_text(encoding="utf-8"))
    assert report["split"] == split
    assert report["acc"] == pytest.approx(2 / 3)
    assert report["macro_precision"] == pytest.approx(0.75)
    assert report["macro_recall"] == pytest.approx(0.75)
    assert report["macro_f1"] == pytest.approx(2 / 3)
    assert report["top5"] == 1.0
    with np.load(tmp_path / f"predictions_{split}.npz") as saved:
        assert saved["image_index"].tolist() == [7, 9, 12]
        assert saved["preds"].tolist() == [0, 0, 1]
    matrix = pd.read_csv(tmp_path / f"confusion_{split}_counts.csv", index_col=0)
    assert matrix.index.tolist() == ["bird A", "bird B"]
    assert matrix.columns.tolist() == ["bird A", "bird B"]
    assert matrix.values.tolist() == [[1, 0], [1, 1]]
    assert matrix.values.sum() == 3
    normalized = pd.read_csv(tmp_path / f"confusion_{split}_normalized.csv", index_col=0)
    assert normalized.values.tolist() == [[1., 0.], [0.5, 0.5]]
    for kind in ("counts", "normalized"):
        assert (tmp_path / f"confusion_{split}_{kind}.png").is_file()


def test_confusion_absent_class_and_large_plot(tmp_path):
    from src.visualization.confusion import save_confusion_outputs
    matrix = np.zeros((200, 200), dtype=int)
    matrix[0, 1] = 2
    save_confusion_outputs(matrix, [f"bird {i}" for i in range(200)], tmp_path, "test")
    normalized = pd.read_csv(tmp_path / "confusion_test_normalized.csv", index_col=0).values
    assert np.isfinite(normalized).all()
    assert normalized[0, 1] == 1
    assert normalized[1:].sum() == 0
