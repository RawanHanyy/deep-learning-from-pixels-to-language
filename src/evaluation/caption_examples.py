"""Generated-vs-reference caption examples (torch-free).

Reads a ``predictions_{val,test}.json`` written by
``python -m src.evaluation.caption_test`` / ``caption_inference`` and writes, for
a reproducible selection of images (best / typical / worst by CIDEr-D plus a
seeded random draw):

* ``generated_vs_reference.md``   - table for the report
* ``generated_vs_reference.csv``  - same rows, machine readable
* ``generated_vs_reference.png``  - image grid (only when an image loader is given)
"""

from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.caption_metrics import score_captions


def load_predictions(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not data:
        raise ValueError(f"{path} is empty")
    return data


def select_examples(per_image_cider: dict[str, float], n_each: int = 3,
                    n_random: int = 4, seed: int = 0) -> list[tuple[str, str]]:
    """Return ``[(image_id, group)]``; groups: best, typical, worst, random.

    Deterministic: ties are broken by image id, the random draw uses ``seed``.
    Each image appears once (first group wins).
    """
    ranked = sorted(per_image_cider, key=lambda i: (per_image_cider[i], i))
    n = len(ranked)
    if n == 0:
        return []
    mid = n // 2
    lo = max(0, mid - n_each // 2)
    groups = [("best", ranked[::-1][:n_each]),
              ("typical", ranked[lo:lo + n_each]),
              ("worst", ranked[:n_each])]
    chosen, seen = [], set()
    for name, ids in groups:
        for i in ids:
            if i not in seen:
                chosen.append((i, name))
                seen.add(i)
    rng = np.random.default_rng(seed)
    pool = [i for i in ranked if i not in seen]
    if pool and n_random:
        for k in rng.choice(len(pool), min(n_random, len(pool)), replace=False):
            chosen.append((pool[int(k)], "random"))
    return chosen


def build_rows(data: dict, chosen, per_image: dict, max_refs: int = 3) -> list[dict]:
    rows = []
    for image_id, group in chosen:
        rec = data[image_id]
        s = per_image[image_id]
        rows.append({
            "image_id": image_id, "group": group,
            "generated": rec["prediction"],
            "reference_1": rec["references"][0] if rec["references"] else "",
            "other_references": " || ".join(rec["references"][1:max_refs]),
            "cider_d": round(float(s["cider_d"]), 4),
            "rouge_l": round(float(s["rouge_l"]), 4),
            "bleu4": round(float(s.get("bleu4", float("nan"))), 4),
        })
    return rows


def _md_escape(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def rows_to_markdown(rows: list[dict]) -> str:
    out = ["| Group | Image ID | Generated caption | Reference caption | CIDEr-D | ROUGE-L |",
           "|---|---|---|---|---:|---:|"]
    for r in rows:
        out.append(f"| {r['group']} | {r['image_id']} | {_md_escape(r['generated'])} | "
                   f"{_md_escape(r['reference_1'])} | {r['cider_d']:.3f} | {r['rouge_l']:.3f} |")
    return "\n".join(out)


def plot_grid(rows: list[dict], image_loader, path, title="Generated vs reference captions"):
    """``image_loader(image_id) -> PIL.Image | None``. Text-only panels when None."""
    cols = 2
    n_rows = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols, figsize=(11, 3.2 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), rows):
        img = image_loader(r["image_id"]) if image_loader else None
        text = (f"[{r['group']}] CIDEr-D {r['cider_d']:.2f}\n"
                f"GEN: {r['generated']}\nREF: {r['reference_1']}")
        if img is not None:
            sub = ax.inset_axes([0, 0, 0.35, 1])
            sub.imshow(img)
            sub.axis("off")
            ax.text(0.38, 0.5, "\n".join(textwrap.fill(t, 40) for t in text.split("\n")),
                    va="center", fontsize=7, transform=ax.transAxes)
        else:
            ax.text(0, 0.5, "\n".join(textwrap.fill(t, 80) for t in text.split("\n")),
                    va="center", fontsize=7, transform=ax.transAxes)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def export_examples(predictions_json, output_dir, n_each: int = 3, n_random: int = 4,
                    seed: int = 0, image_loader=None) -> dict:
    data = load_predictions(predictions_json)
    preds = {i: r["prediction"] for i, r in data.items()}
    refs = {i: list(r["references"]) for i, r in data.items()}
    scored = score_captions(preds, refs)
    per_image = scored["per_image"]
    chosen = select_examples({i: v["cider_d"] for i, v in per_image.items()},
                             n_each, n_random, seed)
    rows = build_rows(data, chosen, per_image)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "generated_vs_reference.md").write_text(rows_to_markdown(rows) + "\n", encoding="utf-8")
    (out / "generated_vs_reference.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "generated_vs_reference.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_grid(rows, image_loader, out / "generated_vs_reference.png")
    return {"n_images": len(data), "n_examples": len(rows), "output_dir": str(out)}
