"""Caption metrics for the Phase 2 benchmark (pure Python, no torch, no Java).

Implements the standard COCO-caption family so numbers are comparable with
published captioning papers:

* BLEU-1..4 (corpus level, closest reference length, COCO smoothing)
* ROUGE-L (beta = 1.2, best reference)
* CIDEr-D (n = 4, sigma = 6, clipped, x10 as in ``pycocoevalcap``)

plus CUB-specific diagnostics: diversity, length statistics and an
attribute (colour / body-part) analysis, because CUB captions are mostly lists
of "<colour> <body part>" facts and n-gram scores alone hide what is wrong.

Tokenisation reuses ``src.data.caption_vocab.tokenize`` (lower-case word
tokens, the same rule used to build the training vocabulary), so predictions
and references are scored on exactly the tokens the model was trained on.

Cross-checked against ``pycocoevalcap`` (Bleu, Rouge, Cider) in
``tests/test_caption_metrics.py``; METEOR/SPICE need Java and are not
reimplemented here.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

try:  # the project tokenizer; fall back so the module also works standalone
    from src.data.caption_vocab import tokenize
except Exception:  # pragma: no cover
    _TOKEN = re.compile(r"\b\w+(?:['’]\w+)*\b", re.UNICODE)

    def tokenize(caption: str) -> list[str]:
        return _TOKEN.findall(caption.casefold())


# ----------------------------------------------------------------- helpers
def ngram_counts(tokens: list[str], max_n: int = 4) -> Counter:
    counts: Counter = Counter()
    for n in range(1, max_n + 1):
        for i in range(len(tokens) - n + 1):
            counts[tuple(tokens[i:i + n])] += 1
    return counts


def _check_inputs(predictions: dict, references: dict) -> list:
    if set(predictions) != set(references):
        missing = set(references) ^ set(predictions)
        raise ValueError(
            f"predictions and references cover different images "
            f"({len(missing)} ids differ, e.g. {sorted(missing)[:3]})"
        )
    ids = sorted(predictions)
    if not ids:
        raise ValueError("nothing to score")
    for image_id in ids:
        if not references[image_id]:
            raise ValueError(f"image {image_id} has no reference captions")
    return ids


def prepare(predictions: dict[str, str], references: dict[str, list[str]]):
    """Tokenise once. Returns ``ids, hyp_tokens, ref_tokens``."""
    ids = _check_inputs(predictions, references)
    hyp = {i: tokenize(predictions[i]) for i in ids}
    ref = {i: [tokenize(r) for r in references[i]] for i in ids}
    return ids, hyp, ref


# -------------------------------------------------------------------- BLEU
def bleu_scores(hyp: dict, ref: dict, max_n: int = 4) -> dict:
    """Corpus BLEU-1..max_n with the COCO-caption conventions."""
    tiny, small = 1e-15, 1e-9  # COCO-caption smoothing constants
    clipped = [0] * max_n
    total = [0] * max_n
    hyp_len = 0
    ref_len = 0
    for image_id, h in hyp.items():
        refs = ref[image_id]
        hyp_len += len(h)
        # closest reference length (ties -> the shorter one)
        ref_len += min((abs(len(r) - len(h)), len(r)) for r in refs)[1]
        h_counts = ngram_counts(h, max_n)
        max_ref: Counter = Counter()
        for r in refs:
            for gram, c in ngram_counts(r, max_n).items():
                if c > max_ref[gram]:
                    max_ref[gram] = c
        for gram, c in h_counts.items():
            n = len(gram) - 1
            clipped[n] += min(c, max_ref.get(gram, 0))
        for n in range(max_n):
            total[n] += max(len(h) - n, 0)

    bleu = [1.0] * max_n
    for k in range(max_n):
        for n in range(k + 1):
            bleu[k] *= (clipped[n] + tiny) / (total[n] + small)
        bleu[k] = bleu[k] ** (1.0 / (k + 1))
    ratio = (hyp_len + tiny) / (ref_len + small)
    if ratio < 1:
        penalty = math.exp(1 - 1 / ratio)
        bleu = [b * penalty for b in bleu]
    return {f"bleu{k + 1}": float(bleu[k]) for k in range(max_n)}


# ----------------------------------------------------------------- ROUGE-L
def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_per_image(hyp: dict, ref: dict, beta: float = 1.2) -> dict:
    scores = {}
    for image_id, h in hyp.items():
        best_p = best_r = 0.0
        for r in ref[image_id]:
            lcs = _lcs(h, r)
            best_p = max(best_p, lcs / len(h) if h else 0.0)
            best_r = max(best_r, lcs / len(r) if r else 0.0)
        if best_p and best_r:
            scores[image_id] = ((1 + beta ** 2) * best_p * best_r
                                / (best_r + beta ** 2 * best_p))
        else:
            scores[image_id] = 0.0
    return scores


# ----------------------------------------------------------------- CIDEr-D
class CiderD:
    """CIDEr-D following ``pycocoevalcap`` (document frequency from the
    reference set being evaluated, clipping, Gaussian length penalty,
    final x10). The bigram-based length term is kept exactly as in the
    reference implementation so numbers agree with published tools."""

    def __init__(self, n: int = 4, sigma: float = 6.0):
        self.n = n
        self.sigma = sigma

    def _doc_frequency(self, ref: dict) -> tuple[dict, float]:
        df: dict = defaultdict(float)
        for refs in ref.values():
            for gram in {g for r in refs for g in ngram_counts(r, self.n)}:
                df[gram] += 1.0
        return df, math.log(float(len(ref)))

    def _vector(self, counts: Counter, df: dict, log_n: float):
        vec = [defaultdict(float) for _ in range(self.n)]
        norm = [0.0] * self.n
        length = 0
        for gram, tf in counts.items():
            k = len(gram) - 1
            idf = math.log(max(1.0, df.get(gram, 0.0)))
            vec[k][gram] = float(tf) * (log_n - idf)
            norm[k] += vec[k][gram] ** 2
            if k == 1:
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def _sim(self, vh, vr, nh, nr, lh, lr):
        delta = float(lh - lr)
        val = np.zeros(self.n)
        for k in range(self.n):
            for gram, _ in vh[k].items():
                val[k] += min(vh[k][gram], vr[k][gram]) * vr[k][gram]
            if nh[k] != 0 and nr[k] != 0:
                val[k] /= nh[k] * nr[k]
            val[k] *= math.exp(-(delta ** 2) / (2 * self.sigma ** 2))
        return val

    def per_image(self, hyp: dict, ref: dict) -> dict:
        df, log_n = self._doc_frequency(ref)
        scores = {}
        for image_id, h in hyp.items():
            vh, nh, lh = self._vector(ngram_counts(h, self.n), df, log_n)
            total = np.zeros(self.n)
            for r in ref[image_id]:
                vr, nr, lr = self._vector(ngram_counts(r, self.n), df, log_n)
                total += self._sim(vh, vr, nh, nr, lh, lr)
            scores[image_id] = float(np.mean(total) / len(ref[image_id]) * 10.0)
        return scores


# --------------------------------------------------------- aggregate score
def score_captions(predictions: dict[str, str],
                   references: dict[str, list[str]]) -> dict:
    """Corpus metrics + per-image scores.

    Returns ``{"corpus": {...}, "per_image": {image_id: {...}}}``. CIDEr-D is
    reported on the raw scale (about 0-10); multiply by 100 to compare with
    papers that print percentages.
    """
    ids, hyp, ref = prepare(predictions, references)
    rouge = rouge_l_per_image(hyp, ref)
    cider = CiderD().per_image(hyp, ref)
    corpus = {
        **bleu_scores(hyp, ref),
        "rouge_l": float(np.mean([rouge[i] for i in ids])),
        "cider_d": float(np.mean([cider[i] for i in ids])),
        "n_images": len(ids),
    }
    per_image = {i: {"rouge_l": rouge[i], "cider_d": cider[i]} for i in ids}
    return {"corpus": corpus, "per_image": per_image}


def bootstrap_ci(values, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile-bootstrap interval of per-image scores."""
    arr = np.asarray(list(values), dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return (float(arr.mean()),
            float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)))


def paired_bootstrap_diff(a: dict, b: dict, n_boot: int = 1000,
                          seed: int = 0) -> dict:
    """Paired difference ``a - b`` of per-image scores (same image ids)."""
    ids = sorted(a)
    if ids != sorted(b):
        raise ValueError("score dictionaries cover different images")
    diff = np.array([a[i] - b[i] for i in ids])
    mean, lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    return {"mean_diff": mean, "ci_low": lo, "ci_high": hi,
            "a_better_fraction": float((diff > 0).mean()),
            "significant": bool(lo > 0 or hi < 0)}


# ------------------------------------------------------------- diagnostics
def diversity_stats(predictions: dict[str, str],
                    references: dict[str, list[str]],
                    unk_token: str = "<unk>") -> dict:
    """How varied / degenerate the generated captions are."""
    ids = sorted(predictions)
    toks = {i: tokenize(predictions[i]) for i in ids}
    texts = [" ".join(toks[i]) for i in ids]
    most_common, most_common_count = Counter(texts).most_common(1)[0]
    pred_vocab = {t for i in ids for t in toks[i]}
    ref_vocab = {t for i in ids for r in references[i] for t in tokenize(r)}
    ref_lens = [len(tokenize(r)) for i in ids for r in references[i]]
    pred_lens = [len(toks[i]) for i in ids]

    def repeated_bigram(tokens):
        bigrams = list(zip(tokens, tokens[1:]))
        return len(bigrams) != len(set(bigrams))

    return {
        "unique_caption_fraction": len(set(texts)) / len(texts),
        "most_common_caption": most_common,
        "most_common_caption_share": most_common_count / len(texts),
        "pred_vocab_size": len(pred_vocab),
        "ref_vocab_size": len(ref_vocab),
        "vocab_coverage": len(pred_vocab) / max(len(ref_vocab), 1),
        "mean_pred_length": float(np.mean(pred_lens)),
        "mean_ref_length": float(np.mean(ref_lens)),
        "empty_caption_fraction": float(np.mean([l == 0 for l in pred_lens])),
        "repeated_bigram_fraction": float(
            np.mean([repeated_bigram(toks[i]) for i in ids])),
        "unk_fraction": float(np.mean(
            [unk_token.strip("<>") in toks[i] or unk_token in predictions[i]
             for i in ids])),
    }


COLOR_WORDS = frozenset({
    "white", "black", "brown", "grey", "gray", "yellow", "red", "blue",
    "green", "orange", "pink", "purple", "buff", "olive", "tan", "cream",
    "rufous", "iridescent", "silver", "golden",
})
PART_WORDS = frozenset({
    "beak", "bill", "crown", "head", "breast", "belly", "back", "wing",
    "wings", "tail", "throat", "nape", "forehead", "eye", "eyes", "eyering",
    "leg", "legs", "feet", "foot", "neck", "rump", "chest", "body",
    "underparts", "upperparts", "feathers", "cheek", "eyebrow", "stripe",
})


def _colors(tokens) -> set:
    return {t for t in tokens if t in COLOR_WORDS}


def _color_part_pairs(tokens, window: int = 3) -> set:
    """(colour, part) pairs where a colour word precedes a body-part word
    within ``window`` tokens, e.g. "yellow breast", "black and white wing"."""
    pairs = set()
    for j, token in enumerate(tokens):
        if token in PART_WORDS:
            for k in range(max(0, j - window), j):
                if tokens[k] in COLOR_WORDS:
                    pairs.add((tokens[k], token))
    return pairs


def attribute_scores(predictions: dict[str, str],
                     references: dict[str, list[str]],
                     consensus: int = 2) -> dict:
    """Colour / part-colour agreement with the human references.

    * colour recall    : share of colours named by >= ``consensus`` references
                         that the prediction also mentions
    * colour precision : share of predicted colours that at least one
                         reference mentions
    * pair F1          : same two quantities for (colour, body-part) pairs
    Images where the references name no colour (or pair) are skipped for
    recall; images with no predicted colour are skipped for precision.
    """
    out = {"color_recall": [], "color_precision": [],
           "pair_recall": [], "pair_precision": []}
    per_image = {}
    for image_id in sorted(predictions):
        h = tokenize(predictions[image_id])
        refs = [tokenize(r) for r in references[image_id]]
        entry = {}
        for name, getter in (("color", _colors), ("pair", _color_part_pairs)):
            pred = getter(h)
            votes: Counter = Counter()
            union: set = set()
            for r in refs:
                items = getter(r)
                union |= items
                votes.update(items)
            agreed = {k for k, v in votes.items() if v >= consensus}
            if agreed:
                recall = len(pred & agreed) / len(agreed)
                out[f"{name}_recall"].append(recall)
                entry[f"{name}_recall"] = recall
            if pred:
                precision = len(pred & union) / len(pred)
                out[f"{name}_precision"].append(precision)
                entry[f"{name}_precision"] = precision
        per_image[image_id] = entry
    summary = {k: float(np.mean(v)) if v else float("nan")
               for k, v in out.items()}
    p, r = summary["pair_precision"], summary["pair_recall"]
    summary["pair_f1"] = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"summary": summary, "per_image": per_image}
