"""Caption benchmark: score model runs and fair baselines on the same images.

Input is the ``predictions_test.json`` written by Mariam's
``python -m src.evaluation.caption_test --run-dir <run>`` (or the validation
export from ``caption_inference``)::

    {image_id: {"prediction": str, "references": [str, ...], "image_index": int, ...}}

Everything here is pure Python / numpy / matplotlib. Anything that needs the
encoder or the HF dataset lives in ``caption_runtime.py``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.caption_metrics import (
    attribute_scores, diversity_stats, paired_bootstrap_diff,
    rouge_l_per_image, bootstrap_ci, score_captions, tokenize,
)

METRIC_KEYS = ["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider_d"]


# ------------------------------------------------------------------ loading
def load_predictions(path) -> tuple[dict, dict, dict]:
    """Return ``(predictions, references, meta)`` keyed by image_id."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not data:
        raise ValueError(f"{path} is empty")
    preds, refs, meta = {}, {}, {}
    for image_id, rec in data.items():
        preds[image_id] = rec["prediction"]
        refs[image_id] = list(rec["references"])
        meta[image_id] = {k: v for k, v in rec.items()
                          if k not in ("prediction", "references")}
    return preds, refs, meta


def assert_same_images(named_preds: dict[str, dict]) -> None:
    """Fair comparison guard: every system must cover identical images."""
    names = list(named_preds)
    base = set(named_preds[names[0]])
    for name in names[1:]:
        if set(named_preds[name]) != base:
            raise ValueError(f"'{name}' covers different images than '{names[0]}'")


# ---------------------------------------------------------------- baselines
def human_ceiling(references: dict[str, list[str]], seed: int = 0) -> dict[str, str]:
    """Hold out one reference per image as the 'prediction'; the rest remain
    the references. Returns (predictions, remaining references)."""
    rng = np.random.default_rng(seed)
    preds, rest = {}, {}
    for image_id in sorted(references):
        refs = references[image_id]
        if len(refs) < 2:
            continue
        k = int(rng.integers(0, len(refs)))
        preds[image_id] = refs[k]
        rest[image_id] = refs[:k] + refs[k + 1:]
    return preds, rest


def constant_caption_baseline(train_captions: list[list[str]], image_ids: list[str],
                              n_candidates: int = 100, n_images: int = 100,
                              seed: int = 0) -> tuple[dict[str, str], str]:
    """One caption for every image, picked on *training* captions only: the
    candidate with the best mean ROUGE-L against other training images."""
    rng = np.random.default_rng(seed)
    flat = [c for caps in train_captions for c in caps]
    cand = [flat[i] for i in rng.choice(len(flat), min(n_candidates, len(flat)), replace=False)]
    imgs = rng.choice(len(train_captions), min(n_images, len(train_captions)), replace=False)
    refs = {str(i): [tokenize(c) for c in train_captions[i]] for i in imgs}
    best, best_score = cand[0], -1.0
    for c in cand:
        h = {k: tokenize(c) for k in refs}
        score = float(np.mean(list(rouge_l_per_image(h, refs).values())))
        if score > best_score:
            best, best_score = c, score
    return {i: best for i in image_ids}, best


def retrieval_baseline(train_features: np.ndarray, train_captions: list[list[str]],
                       test_features: np.ndarray, test_ids: list[str]) -> dict[str, str]:
    """Nearest-neighbour caption transfer with the *same frozen encoder*:
    copy the most 'central' caption (best ROUGE-L against its siblings) of the
    most similar training image (cosine similarity)."""
    tf = train_features / np.maximum(np.linalg.norm(train_features, axis=1, keepdims=True), 1e-9)
    qf = test_features / np.maximum(np.linalg.norm(test_features, axis=1, keepdims=True), 1e-9)
    nearest = (qf @ tf.T).argmax(axis=1)
    centre_cache: dict[int, str] = {}

    def central(i: int) -> str:
        if i not in centre_cache:
            caps = train_captions[i]
            toks = [tokenize(c) for c in caps]
            best, best_s = caps[0], -1.0
            for a, ca in enumerate(caps):
                others = [j for j in range(len(caps)) if j != a]
                if not others:
                    continue
                s = float(np.mean([
                    rouge_l_per_image({"x": toks[j]}, {"x": [toks[a]]})["x"]
                    for j in others]))
                if s > best_s:
                    best, best_s = ca, s
            centre_cache[i] = best
        return centre_cache[i]

    return {tid: central(int(n)) for tid, n in zip(test_ids, nearest)}


# --------------------------------------------------------------- evaluation
def evaluate_system(name: str, predictions: dict, references: dict,
                    n_boot: int = 1000) -> dict:
    """Full metric bundle for one system."""
    scored = score_captions(predictions, references)
    attrs = attribute_scores(predictions, references)
    cider_mean, cider_lo, cider_hi = bootstrap_ci(
        [v["cider_d"] for v in scored["per_image"].values()], n_boot=n_boot)
    return {
        "name": name,
        "corpus": scored["corpus"],
        "cider_d_ci95": [cider_lo, cider_hi],
        "attributes": attrs["summary"],
        "diversity": diversity_stats(predictions, references),
        "_per_image": scored["per_image"],
        "_attr_per_image": attrs["per_image"],
    }


def compare_to_reference(systems: dict[str, dict], reference_name: str,
                         n_boot: int = 1000) -> dict:
    """Paired bootstrap of CIDEr-D and ROUGE-L of each system vs the reference."""
    ref = systems[reference_name]["_per_image"]
    out = {}
    for name, s in systems.items():
        if name == reference_name:
            continue
        out[name] = {
            m: paired_bootstrap_diff(
                {i: v[m] for i, v in s["_per_image"].items()},
                {i: v[m] for i, v in ref.items()}, n_boot=n_boot)
            for m in ("cider_d", "rouge_l")}
    return out


def strip_private(system: dict) -> dict:
    return {k: v for k, v in system.items() if not k.startswith("_")}


# ----------------------------------------------------------- failure cases
def failure_cases(system: dict, predictions: dict, references: dict, k: int = 12) -> list[dict]:
    """Worst images by CIDEr-D (ties by id), each tagged with a reason."""
    per = system["_per_image"]
    attr = system["_attr_per_image"]
    ranked = sorted(per, key=lambda i: (per[i]["cider_d"], i))[:k]
    cases = []
    for i in ranked:
        toks = tokenize(predictions[i])
        reasons = []
        if not toks:
            reasons.append("empty caption")
        bigrams = list(zip(toks, toks[1:]))
        if len(bigrams) != len(set(bigrams)):
            reasons.append("repeated phrase")
        if "<unk>" in predictions[i]:
            reasons.append("unknown token")
        a = attr.get(i, {})
        if a.get("color_recall", 1.0) < 0.5:
            reasons.append("missed colours the references agree on")
        if a.get("color_precision", 1.0) < 0.5:
            reasons.append("mentions colours no reference mentions")
        if not reasons:
            reasons.append("wording differs from references")
        cases.append({"image_id": i, "cider_d": per[i]["cider_d"],
                      "prediction": predictions[i],
                      "references": references[i][:3], "reasons": reasons})
    return cases


# -------------------------------------------------------------------- plots
def plot_metric_bars(systems: dict[str, dict], path, metrics=("bleu4", "rouge_l", "cider_d")):
    names = list(systems)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.2))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        vals = [systems[n]["corpus"][m] for n in names]
        bars = ax.bar(range(len(names)), vals, color="#4c72b0")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_title(m.upper().replace("_", "-"))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cider_hist(systems: dict[str, dict], path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, s in systems.items():
        ax.hist([v["cider_d"] for v in s["_per_image"].values()], bins=40,
                alpha=0.45, label=name)
    ax.set_xlabel("per-image CIDEr-D")
    ax.set_ylabel("images")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_attribute_bars(systems: dict[str, dict], path):
    keys = ["color_recall", "color_precision", "pair_recall", "pair_precision"]
    names = list(systems)
    x = np.arange(len(keys))
    w = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, n in enumerate(names):
        ax.bar(x + j * w, [systems[n]["attributes"][k] for k in keys], w, label=n)
    ax.set_xticks(x + w * (len(names) - 1) / 2)
    ax.set_xticklabels(["colour recall", "colour precision", "colour+part recall", "colour+part precision"], fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_failure_gallery(cases: list[dict], image_loader, path, title="Largest-error captions"):
    """``image_loader(image_id) -> PIL image | None``; text-only if None."""
    n = len(cases)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.1 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, c in zip(axes.ravel(), cases):
        img = image_loader(c["image_id"]) if image_loader else None
        text = (f"PRED: {c['prediction']}\nREF: {c['references'][0]}\n"
                f"CIDEr-D {c['cider_d']:.2f} | {'; '.join(c['reasons'])}")
        if img is not None:
            sub = ax.inset_axes([0, 0, 0.35, 1])
            sub.imshow(img)
            sub.axis("off")
            ax.text(0.38, 0.5, _wrap(text, 42), va="center", fontsize=7, transform=ax.transAxes)
        else:
            ax.text(0, 0.5, _wrap(text, 80), va="center", fontsize=7, transform=ax.transAxes)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _wrap(text: str, width: int) -> str:
    import textwrap
    return "\n".join(textwrap.fill(line, width) for line in text.split("\n"))


# ------------------------------------------------------------------- driver
def run_caption_benchmark(named_predictions: dict[str, Path], output_dir,
                          extra_systems: dict[str, dict] | None = None,
                          train_captions: list[list[str]] | None = None,
                          image_loader=None, n_boot: int = 1000,
                          reference_name: str | None = None, seed: int = 0) -> dict:
    """Score every run in ``named_predictions`` ({label: predictions_*.json})
    plus optional ``extra_systems`` ({label: {image_id: caption}}) on the SAME
    reference captions, write tables, plots and failure cases."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    loaded = {n: load_predictions(p) for n, p in named_predictions.items()}
    assert_same_images({n: v[0] for n, v in loaded.items()})
    first = next(iter(loaded))
    refs = loaded[first][1]
    ids = sorted(refs)
    for n, (_, r, _) in loaded.items():
        if {i: r[i] for i in ids} != refs:
            raise ValueError(f"'{n}' uses different reference captions than '{first}'")

    preds = {n: v[0] for n, v in loaded.items()}
    for n, p in (extra_systems or {}).items():
        if set(p) != set(ids):
            raise ValueError(f"extra system '{n}' does not cover the same images")
        preds[n] = p

    if train_captions:
        const, text = constant_caption_baseline(train_captions, ids, seed=seed)
        preds["baseline: one generic caption"] = const

    systems = {n: evaluate_system(n, p, refs, n_boot) for n, p in preds.items()}

    # Human ceiling is scored against n-1 references, so it is reported
    # separately (a different reference set) instead of in the ranking.
    h_pred, h_refs = human_ceiling(refs, seed)
    human = evaluate_system("human (one reference vs the rest)", h_pred, h_refs, n_boot)

    reference_name = reference_name or first
    comparisons = compare_to_reference(systems, reference_name, n_boot)

    rows = []
    for n, s in systems.items():
        rows.append({"system": n, **{k: s["corpus"][k] for k in METRIC_KEYS},
                     "cider_d_x100": s["corpus"]["cider_d"] * 100,
                     "color_recall": s["attributes"]["color_recall"],
                     "pair_f1": s["attributes"]["pair_f1"],
                     "unique_caption_fraction": s["diversity"]["unique_caption_fraction"],
                     "mean_length": s["diversity"]["mean_pred_length"]})
    with (out / "caption_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cases = {n: failure_cases(systems[n], preds[n], refs) for n in named_predictions}
    summary = {"n_images": len(ids), "reference_system": reference_name,
               "systems": {n: strip_private(s) for n, s in systems.items()},
               "human_ceiling": strip_private(human),
               "paired_vs_reference": comparisons,
               "notes": ["Same images, references, tokenizer and metric code for every row.",
                         "CIDEr-D is on the raw scale; x100 for papers that print percentages.",
                         "Human ceiling uses n-1 references, so it is not directly rankable."]}
    (out / "caption_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "caption_failures.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")

    plot_metric_bars(systems, out / "caption_metrics.png")
    plot_cider_hist(systems, out / "caption_cider_hist.png")
    plot_attribute_bars(systems, out / "caption_attributes.png")
    for n, c in cases.items():
        safe = "".join(ch if ch.isalnum() else "_" for ch in n)
        plot_failure_gallery(c, image_loader, out / f"caption_failures_{safe}.png",
                             title=f"{n}: lowest CIDEr-D captions")
    return summary
