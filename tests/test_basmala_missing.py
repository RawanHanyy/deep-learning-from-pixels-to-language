"""Checks for the Basmala 'missing parts' tools on synthetic data (no downloads, no GPU)."""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from src.evaluation import basmala_missing_report as rep
from src.evaluation import caption_benchmark as cap
from src.evaluation import caption_examples as ex
from src.evaluation import classification_external_benchmark as clsx

WORDS = "this bird has a yellow breast black wing white belly and short beak red crown".split()
ROOT = Path(__file__).resolve().parents[1]


def _caption(rng):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 12)))


@pytest.fixture
def preds_file(tmp_path):
    rng = random.Random(1)
    refs = {str(i): [_caption(rng) for _ in range(10)] for i in range(40)}
    data = {i: {"prediction": refs[i][0] if int(i) % 2 else _caption(rng),
                "references": r, "image_index": int(i)} for i, r in refs.items()}
    p = tmp_path / "predictions_test.json"
    p.write_text(json.dumps(data))
    return p


def test_select_examples_is_deterministic_and_unique():
    scores = {str(i): i / 10 for i in range(30)}
    a = ex.select_examples(scores, 3, 4, seed=0)
    assert a == ex.select_examples(scores, 3, 4, seed=0)
    assert len({i for i, _ in a}) == len(a)
    groups = {g for _, g in a}
    assert {"best", "typical", "worst"} <= groups
    best = [i for i, g in a if g == "best"]
    assert best[0] == "29"


def test_export_examples_writes_all_files(tmp_path, preds_file):
    info = ex.export_examples(preds_file, tmp_path / "ex", n_each=2, n_random=3)
    assert info["n_examples"] >= 6
    for n in ("generated_vs_reference.md", ".csv", ".json", ".png"):
        name = n if n.startswith("generated") else "generated_vs_reference" + n
        assert (tmp_path / "ex" / name).is_file()
    md = (tmp_path / "ex" / "generated_vs_reference.md").read_text()
    assert "Generated caption" in md and md.count("\n") >= 7


def test_markdown_escapes_pipes():
    rows = [{"group": "best", "image_id": "1", "generated": "a | b", "reference_1": "c\nd",
             "cider_d": 1.0, "rouge_l": 0.5}]
    md = ex.rows_to_markdown(rows)
    assert "a \\| b" in md and "c d" in md


def test_classification_benchmark_fallback_and_csv(tmp_path):
    s = clsx.run(None, None, tmp_path / "c")
    assert "recorded" in s["team_source"]
    md = (tmp_path / "c" / "classification_external.md").read_text()
    assert "75.72" in md and "TO VERIFY" in md
    assert (tmp_path / "c" / "classification_external.png").is_file()


def test_classification_benchmark_reads_measured_csv(tmp_path):
    csv_path = tmp_path / "t.csv"
    csv_path.write_text("model,acc,top5,macro_f1\nres,0.80,0.95,0.79\n")
    pub = tmp_path / "p.json"
    pub.write_text(json.dumps([{"name": "X", "top1": 90.0, "paper": "P", "verified": True}]))
    s = clsx.run(csv_path, pub, tmp_path / "c")
    assert s["team_source"].startswith("measured")
    assert {r["system"] for r in s["rows"]} == {"res", "X"}
    assert "yes" in (tmp_path / "c" / "classification_external.md").read_text()


def test_published_entry_needs_name_and_top1(tmp_path):
    bad = tmp_path / "b.json"
    bad.write_text(json.dumps([{"name": "x"}]))
    with pytest.raises(ValueError):
        clsx.load_published(bad)


def test_failure_analysis_counts_reasons():
    f = {"m": [{"image_id": "1", "cider_d": 0.0, "prediction": "a a a a", "references": ["r"],
                "reasons": ["repeated phrase"]},
               {"image_id": "2", "cider_d": 0.1, "prediction": "b", "references": ["r"],
                "reasons": ["repeated phrase", "unknown token"]}]}
    text = rep.failure_analysis(f)
    assert "repeated phrase: 2/2" in text and "unknown token: 1/2" in text


def test_full_report_from_benchmark_outputs(tmp_path, preds_file):
    train = [[_caption(random.Random(i)) for _ in range(5)] for i in range(30)]
    cdir = tmp_path / "cap"
    cap.run_caption_benchmark({"m": preds_file}, cdir, train_captions=train, n_boot=50)
    ex.export_examples(preds_file, tmp_path / "ex")
    clsx.run(None, None, tmp_path / "cls")
    out = rep.build(str(cdir), str(tmp_path / "ex"), str(tmp_path / "cls"), str(tmp_path / "r.md"))
    text = out.read_text()
    for needle in ("Image captioning", "Failure analysis", "Generated vs reference",
                   "Classification - external benchmark"):
        assert needle in text
    with pytest.raises(FileExistsError):
        rep.build(str(cdir), None, None, str(out))


def test_driver_refuses_missing_run_dir(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_basmala_missing.py"),
                        "--caption-run-dir", str(tmp_path / "nope"), "--dry-run"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 2 and "not found" in r.stdout


def test_driver_dry_run_ok(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "best.pt").write_bytes(b"x")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_basmala_missing.py"),
                        "--caption-run-dir", str(run), "--dry-run"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert "run folder OK" in r.stdout
