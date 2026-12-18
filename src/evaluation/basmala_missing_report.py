"""Assemble the evaluation section for the parts that were still missing:
captioning results, generated-vs-reference examples, captioning failure analysis,
external captioning benchmark and external classification benchmark.

All numbers are read from the JSON/CSV/Markdown files produced by the benchmark
runs; nothing is typed by hand.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.evaluation.phase2_report import caption_section


def failure_analysis(failures: dict) -> str:
    """Summarise ``caption_failures.json`` ({system: [case, ...]})."""
    if not failures:
        return "No failure cases were recorded."
    lines = []
    for system, cases in failures.items():
        counts = Counter(r for c in cases for r in c["reasons"])
        total = max(len(cases), 1)
        lines.append(f"**{system}** - the {len(cases)} lowest-scoring captions:")
        lines.append("")
        for reason, n in counts.most_common():
            lines.append(f"- {reason}: {n}/{total} cases")
        worst = cases[0]
        lines += ["", f"Worst case (image `{worst['image_id']}`, CIDEr-D {worst['cider_d']:.2f}):",
                  f"- generated: {worst['prediction']}",
                  f"- reference: {worst['references'][0] if worst['references'] else ''}", ""]
    return "\n".join(lines)


def _read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def build(caption_dir: str | None, examples_dir: str | None, classification_dir: str | None,
          output: str, split_label: str = "official test") -> Path:
    out = Path(output)
    if out.exists():
        raise FileExistsError(f"{out} already exists - choose a fresh file name")
    parts = ["# Evaluation and benchmarking - captioning and external benchmarks", ""]
    if caption_dir:
        cdir = Path(caption_dir)
        summary = json.loads((cdir / "caption_summary.json").read_text(encoding="utf-8"))
        parts += [f"## Image captioning ({split_label} split)", "", caption_section(summary)]
        failures = cdir / "caption_failures.json"
        if failures.is_file():
            parts += ["### Failure analysis", "",
                      failure_analysis(json.loads(failures.read_text(encoding="utf-8"))), ""]
    if examples_dir:
        text = _read(Path(examples_dir) / "generated_vs_reference.md")
        if text:
            parts += ["### Generated vs reference captions", "",
                      "Best, typical and worst captions by CIDEr-D plus a seeded random draw "
                      "(`generated_vs_reference.png` shows them with their images).", "", text, ""]
    if classification_dir:
        text = _read(Path(classification_dir) / "classification_external.md")
        if text:
            parts += ["## Classification - external benchmark", "", text,
                      "Figure: `classification_external.png`.", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    return out
