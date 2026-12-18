"""Pure-python parts of scripts/run_caption_pipeline.py (no torch, no downloads)."""
import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_caption_pipeline", ROOT / "scripts" / "run_caption_pipeline.py")
pipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipe)


def _fake_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    hist = [{"epoch": i, "train_token_loss": 3 / i, "val_token_loss": 3.2 / i + (0.05 * i if i > 4 else 0)}
            for i in range(1, 9)]
    (run / "history.json").write_text(json.dumps(hist))
    (run / "vocab.json").write_text(json.dumps({"tokens": ["<pad>", "a", "b"]}))
    shutil.copy(ROOT / "configs" / "caption_baseline.yaml", run / "config.yaml")
    return run


def test_run_summary_picks_lowest_validation_epoch(tmp_path):
    run = _fake_run(tmp_path)
    text = pipe.run_summary(run)
    assert "epoch 4" in text and "Vocabulary size: 3" in text
    assert (run / "curves.png").is_file() and (run / "run_summary.md").is_file()


def test_collect_copies_run_files_and_zips(tmp_path, monkeypatch):
    run = _fake_run(tmp_path)
    (run / "best.pt").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    archive = pipe.collect(run, tmp_path / "out")
    assert archive.suffix == ".zip" and archive.is_file()
    assert (tmp_path / "out" / "deliverables" / "caption_run" / "best.pt").is_file()
