"""Caption metrics: hand-checked values and cross-checks against pycocoevalcap."""
import random

import pytest

from src.evaluation.caption_metrics import (
    attribute_scores, diversity_stats, paired_bootstrap_diff, score_captions,
)


def test_identical_caption_scores_one():
    refs = {"a": ["this bird has a red crown"], "b": ["a small black bird"]}
    out = score_captions({k: v[0] for k, v in refs.items()}, refs)["corpus"]
    assert out["bleu1"] == pytest.approx(1.0)
    assert out["rouge_l"] == pytest.approx(1.0)


def test_disjoint_caption_scores_zero():
    refs = {"a": ["red crown"], "b": ["black wing"]}
    out = score_captions({"a": "zzz qqq", "b": "yyy www"}, refs)["corpus"]
    assert out["rouge_l"] == 0.0
    assert out["cider_d"] == 0.0


def test_mismatched_ids_rejected():
    with pytest.raises(ValueError):
        score_captions({"a": "x"}, {"b": ["x"]})


def test_empty_prediction_does_not_crash():
    out = score_captions({"a": ""}, {"a": ["red crown"]})["corpus"]
    assert out["rouge_l"] == 0.0


def test_matches_pycocoevalcap():
    pytest.importorskip("pycocoevalcap")
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    random.seed(1)
    words = "this bird has a yellow breast black wing white belly and short beak".split()
    cap = lambda: " ".join(random.choice(words) for _ in range(random.randint(5, 14)))
    refs = {str(i): [cap() for _ in range(random.randint(5, 10))] for i in range(120)}
    hyp = {k: cap() for k in refs}
    mine = score_captions(hyp, refs)["corpus"]
    res = {k: [v] for k, v in hyp.items()}
    bleu, _ = Bleu(4).compute_score(refs, res, verbose=0)
    rouge, _ = Rouge().compute_score(refs, res)
    cider, _ = Cider().compute_score(refs, res)
    for n in range(4):
        assert mine[f"bleu{n + 1}"] == pytest.approx(bleu[n], abs=1e-6)
    assert mine["rouge_l"] == pytest.approx(rouge, abs=1e-6)
    assert mine["cider_d"] == pytest.approx(cider, abs=1e-6)


def test_attribute_scores_known_case():
    refs = {"a": ["this bird has a yellow breast and black wing",
                  "a yellow breast with black wing",
                  "bird with white belly"]}
    good = attribute_scores({"a": "a bird with a yellow breast and black wing"}, refs)["summary"]
    bad = attribute_scores({"a": "a red bird with a green tail"}, refs)["summary"]
    assert good["color_recall"] == 1.0 and good["pair_recall"] == 1.0
    assert bad["color_precision"] == 0.0


def test_diversity_detects_collapse():
    preds = {str(i): "a bird" for i in range(10)}
    refs = {str(i): ["a small bird"] for i in range(10)}
    d = diversity_stats(preds, refs)
    assert d["unique_caption_fraction"] == pytest.approx(0.1)
    assert d["most_common_caption_share"] == 1.0


def test_paired_bootstrap_detects_gain():
    a = {str(i): 1.0 + 0.01 * i for i in range(50)}
    b = {str(i): 0.5 + 0.01 * i for i in range(50)}
    r = paired_bootstrap_diff(a, b, n_boot=200)
    assert r["significant"] and r["mean_diff"] == pytest.approx(0.5)
