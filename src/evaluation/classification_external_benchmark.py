"""External benchmark for CUB-200-2011 classification (torch-free).

Compares the team's own test results with published CUB-200-2011 numbers.

IMPORTANT - how to read it: published numbers use other input resolutions
(often 448 px), bounding-box / part supervision or other pretraining, so they are
*context*, not an equal-protocol comparison. Every published entry carries a
``verified`` flag; entries with ``verified: false`` were typed from the papers
and must be checked against the paper before the final PDF.

Inputs
------
* team results : ``outputs/transfer_evaluation/transfer_results.csv`` (written by
  ``src.evaluation.transfer``); if the file is missing, the numbers recorded in
  ``docs/transfer_evaluation_results.md`` are used and flagged as such.
* published    : optional JSON list ``[{"name","paper","top1","input","extra_supervision","verified"}]``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Official CUB test split (5,794 images), recorded in docs/transfer_evaluation_results.md
TEAM_RECORDED = [
    {"model": "transfer_resnet18_frozen_3", "acc": 0.5644, "top5": 0.8388, "macro_f1": 0.5656},
    {"model": "transfer_resnet18_finetune", "acc": 0.7182, "top5": 0.9149, "macro_f1": 0.7187},
    {"model": "transfer_resnet50_finetune_4", "acc": 0.7572, "top5": 0.9261, "macro_f1": 0.7571},
]

# Typed from the original papers (CUB-200-2011, top-1 %). CHECK before citing.
PUBLISHED_DEFAULT = [
    {"name": "B-CNN (VGG-16 + VGG-M)", "paper": "Lin et al., ICCV 2015", "top1": 84.1,
     "input": "448 px", "extra_supervision": "none (image labels only)", "verified": False},
    {"name": "NTS-Net (ResNet-50)", "paper": "Yang et al., ECCV 2018", "top1": 87.5,
     "input": "448 px", "extra_supervision": "none (image labels only)", "verified": False},
]


def load_team_results(csv_path=None) -> tuple[list[dict], str]:
    if csv_path and Path(csv_path).is_file():
        rows = []
        with Path(csv_path).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({"model": r["model"], "acc": float(r["acc"]),
                             "top5": float(r.get("top5") or "nan"),
                             "macro_f1": float(r.get("macro_f1") or "nan")})
        if rows:
            return rows, f"measured: {csv_path}"
    return list(TEAM_RECORDED), "recorded in docs/transfer_evaluation_results.md"


def load_published(path=None) -> list[dict]:
    if path and Path(path).is_file():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for d in data:
            if "name" not in d or "top1" not in d:
                raise ValueError("each published entry needs 'name' and 'top1'")
            d.setdefault("paper", "")
            d.setdefault("input", "n/a")
            d.setdefault("extra_supervision", "n/a")
            d.setdefault("verified", False)
        return data
    return [dict(d) for d in PUBLISHED_DEFAULT]


def build_table(team: list[dict], published: list[dict]) -> list[dict]:
    rows = [{"system": r["model"], "source": "this project (official test split, 224 px)",
             "top1": round(r["acc"] * 100, 2), "kind": "ours", "verified": True}
            for r in team]
    rows += [{"system": p["name"], "source": f"{p['paper']}; {p['input']}; {p['extra_supervision']}",
              "top1": float(p["top1"]), "kind": "published", "verified": bool(p["verified"])}
             for p in published]
    return rows


def plot(rows: list[dict], path):
    rows = sorted(rows, key=lambda r: r["top1"])
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(rows) + 1.5))
    colors = ["#4c72b0" if r["kind"] == "ours" else "#999999" for r in rows]
    ax.barh([r["system"] for r in rows], [r["top1"] for r in rows], color=colors)
    for y, r in enumerate(rows):
        ax.text(r["top1"] + 0.3, y, f"{r['top1']:.1f}", va="center", fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("CUB-200-2011 top-1 accuracy (%)")
    ax.set_title("Classification: this project (blue) vs published results (grey)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def to_markdown(rows: list[dict], team_source: str) -> str:
    best = max((r for r in rows if r["kind"] == "ours"), key=lambda r: r["top1"])
    pub = [r for r in rows if r["kind"] == "published"]
    lines = ["| System | Source / protocol | Top-1 (%) | Checked against paper |", "|---|---|---:|:---:|"]
    for r in sorted(rows, key=lambda r: -r["top1"]):
        lines.append(f"| {r['system']} | {r['source']} | {r['top1']:.2f} | "
                     f"{'yes' if r['verified'] else 'TO VERIFY'} |")
    text = [f"Team numbers: {team_source}.", "", *lines, ""]
    if pub:
        gap = max(p["top1"] for p in pub) - best["top1"]
        text.append(f"Our best model ({best['system']}) reaches {best['top1']:.2f}%, "
                    f"{gap:.1f} points below the strongest published reference listed above. "
                    "This gap is expected and is not a like-for-like result: the published systems use "
                    "448 px inputs, specialised fine-grained architectures and longer training, while ours "
                    "is a 224 px ResNet fine-tuned with image-level labels only. The comparison shows that "
                    "the pipeline lands in a sensible range for fine-grained CUB classification rather "
                    "than claiming to beat the state of the art.")
    return "\n".join(text) + "\n"


def run(team_csv=None, published_json=None, output_dir="outputs/evaluation/classification_external") -> dict:
    team, source = load_team_results(team_csv)
    published = load_published(published_json)
    rows = build_table(team, published)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "classification_external.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "classification_external.md").write_text(to_markdown(rows, source), encoding="utf-8")
    plot(rows, out / "classification_external.png")
    summary = {"team_source": source, "rows": rows}
    (out / "classification_external_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--team-csv", default="outputs/transfer_evaluation/transfer_results.csv")
    p.add_argument("--published", default=None, help="optional JSON with published references")
    p.add_argument("--output", default="outputs/evaluation/classification_external")
    a = p.parse_args(argv)
    s = run(a.team_csv, a.published, a.output)
    print(f"classification external benchmark -> {a.output} ({s['team_source']})")


if __name__ == "__main__":
    main()
