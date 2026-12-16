"""Turn the benchmark outputs into the report section (numbers come from the
JSON files, never typed by hand)."""

from __future__ import annotations

import json
from pathlib import Path

# Verified against the paper text (Chen et al., ICCV 2017, Table 1, CUB-200
# rows). Different split, tokenizer pipeline and training data: context only.
PUBLISHED_CUB_CAPTIONING = [
    ("Chen et al. 2017 - MSCOCO-pretrained CNN-LSTM, fine-tuned on CUB captions (ResNet-101)",
     {"BLEU-4": 59.0, "ROUGE-L": 69.7, "CIDEr": 61.1}),
    ("Chen et al. 2017 - same captioner, unpaired adaptation (no paired CUB data)",
     {"BLEU-4": 32.8, "ROUGE-L": 58.6, "CIDEr": 24.8}),
    ("Chen et al. 2017 - DCC baseline",
     {"BLEU-4": 21.4, "ROUGE-L": 46.4, "CIDEr": 11.9}),
]


def _f(x, d=3):
    return "n/a" if x is None or x != x else f"{x:.{d}f}"


def caption_section(summary: dict) -> str:
    rows = ["| System | BLEU-4 | ROUGE-L | CIDEr-D (x100) | Colour recall | Colour+part F1 | Unique captions |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in summary["systems"].items():
        c, a, d = s["corpus"], s["attributes"], s["diversity"]
        rows.append(f"| {name} | {_f(c['bleu4'])} | {_f(c['rouge_l'])} | {_f(c['cider_d'] * 100, 1)} "
                    f"| {_f(a['color_recall'])} | {_f(a['pair_f1'])} | {_f(d['unique_caption_fraction'])} |")
    h = summary["human_ceiling"]
    rows.append(f"| *Human (one reference vs the other n-1)* | {_f(h['corpus']['bleu4'])} | "
                f"{_f(h['corpus']['rouge_l'])} | {_f(h['corpus']['cider_d'] * 100, 1)} | "
                f"{_f(h['attributes']['color_recall'])} | {_f(h['attributes']['pair_f1'])} | "
                f"{_f(h['diversity']['unique_caption_fraction'])} |")
    best = max(summary["systems"], key=lambda n: summary["systems"][n]["corpus"]["cider_d"])
    lines = [f"Scored on {summary['n_images']} images with identical references, tokenizer and metric code "
             "for every row (BLEU/ROUGE-L/CIDEr-D verified against `pycocoevalcap`).", "",
             *rows, "",
             f"Highest CIDEr-D among the compared systems: **{best}**.", ""]
    ref = summary["reference_system"]
    for name, comp in summary["paired_vs_reference"].items():
        c = comp["cider_d"]
        verdict = "a statistically clear difference" if c["significant"] else "no clear difference"
        lines.append(f"- {name} vs {ref}: CIDEr-D difference {c['mean_diff']:+.3f} "
                     f"(95% bootstrap CI {c['ci_low']:+.3f} to {c['ci_high']:+.3f}) - {verdict}.")
    lines += ["", "**Published context (not comparable).** CUB captioning results in the literature "
              "use other train/test splits, other visual encoders and COCO-pretrained decoders, so they "
              "bound what is reachable rather than serve as a head-to-head target:", ""]
    for desc, m in PUBLISHED_CUB_CAPTIONING:
        lines.append(f"- {desc}: " + ", ".join(f"{k} {v}" for k, v in m.items()))
    lines += ["", "Figures: `caption_metrics.png`, `caption_cider_hist.png`, `caption_attributes.png`, "
              "`caption_failures_*.png`. Failure cases with reasons: `caption_failures.json`.", ""]
    return "\n".join(lines)


def colorization_section(summary: dict) -> str:
    cols = ["mae", "mse", "psnr_pooled", "psnr", "ssim", "ab_rmse", "delta_e76", "colorfulness_gap"]
    head = ("| System | MAE | MSE | Pooled PSNR (dB) | Mean image PSNR (dB) | "
            "SSIM | ab RMSE | Delta E76 | Colourfulness gap |")
    rows = [head, "|---|" + "---:|" * len(cols)]
    for name, m in summary["metrics"].items():
        rows.append(f"| {name} | " + " | ".join(
            _f(m[k]["mean"], 8 if k in ("mae", "mse") else 4) for k in cols) + " |")
    lines = [f"All systems used the same **{summary['split']}** split ({summary['n_images']} images) "
             "and grayscale inputs. Lower MAE and MSE indicate smaller RGB errors in [0, 1]. "
             "Higher SSIM indicates greater structural similarity. Pooled PSNR converts overall MSE "
             "to dB. Mean image PSNR averages the individual dB scores. Higher is better for both. "
             "Lower ab RMSE indicates less chroma error. Delta E76 also includes lightness. "
             "A smaller colourfulness gap indicates closer colour strength.", "", *rows, ""]
    ref = summary["reference_model"]
    for base, comp in summary["paired_vs"].get(ref, {}).items():
        gain = comp["ab_rmse"]
        verdict = "clear" if gain["significant"] else "not clear"
        lines.append(f"- {ref} reduced mean ab RMSE against {base} by {gain['mean_gain_of_a']:+.3f} "
                     f"(95% CI {gain['ci_low']:+.3f} to {gain['ci_high']:+.3f}). "
                     f"It won on {gain['a_wins_fraction'] * 100:.1f}% of images. "
                     f"The paired difference was {verdict}.")
    lines += ["", *[f"- {n}" for n in summary.get("notes", [])], "",
              "See `colorization_metrics.png`, `colorization_vs_grey.png`, "
              "`colorization_training_curves.png`, `colorization_gallery_*.png`.", ""]
    return "\n".join(lines)


def build_report(caption_dir: str | None, color_dir: str | None, output: str) -> Path:
    parts = ["# Evaluation and benchmarking (Phase 2)", ""]
    if caption_dir:
        s = json.loads((Path(caption_dir) / "caption_summary.json").read_text(encoding="utf-8"))
        parts += ["## Image captioning", "", caption_section(s)]
    if color_dir:
        s = json.loads((Path(color_dir) / "colorization_summary.json").read_text(encoding="utf-8"))
        parts += ["## Image colorization", "", colorization_section(s)]
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
