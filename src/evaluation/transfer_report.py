"""Build a transfer-only comparison and gallery report from completed evaluations."""
import argparse
import html
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_report(output, document):
    output, document = Path(output), Path(document)
    table = pd.read_csv(output / "transfer_results.csv")
    manifest = pd.read_csv(output / "gallery_manifest.csv")
    protocol = json.loads((output / "protocol.json").read_text())
    if len(table) != 3 or set(manifest.model) != set(table.model):
        raise ValueError("All three model evaluations and galleries must be complete")
    document.parent.mkdir(parents=True, exist_ok=True)

    def link(path):
        return Path(os.path.relpath(Path(path).resolve(), document.parent.resolve())).as_posix()

    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(table))
    labels = ["ResNet18 frozen", "ResNet18 fine-tuned", "ResNet50 fine-tuned"]
    for offset, key, title in [(-0.18, "acc", "Test accuracy"), (0.18, "macro_f1", "Test macro F1")]:
        bars = ax.bar(positions + offset, table[key] * 100, width=0.36, label=title)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xticks(positions, labels)
    ax.set(ylabel="Percent", ylim=(0, 100), title="Transfer models: independently evaluated on 5,794 test images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "transfer_comparison.png", dpi=160)
    plt.close(fig)
    lines = ["# Transfer-learning evaluation and explainability", "",
             "## Evaluation protocol", "",
             "All three checkpoints were evaluated on all 5,794 official CUB test images, "
             "with identical class order and test metadata. Inputs use each checkpoint's saved "
             "224-pixel size and ImageNet normalization, shared aspect-ratio-preserving padding, "
             "and no augmentation. Inference uses CPU FP32, without AMP. No retraining or "
             "test-based model selection was performed.", "",
             "Validation scores and training costs below come from the teammate's saved summaries; "
             "test metrics were independently recomputed from the supplied checkpoints.", "",
             f"Test metadata SHA-256: `{protocol['metadata_sha256']}`.", "",
             "## Results", "",
             "| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Top-5 | Best validation accuracy* | Parameters* | Training minutes* |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for _, row in table.iterrows():
        values = [f"{row[k]*100:.2f}%" for k in ("acc", "macro_precision", "macro_recall", "macro_f1", "top5", "best_validation_accuracy")]
        lines.append(f"| {row.model} | " + " | ".join(values) + f" | {int(row.parameters):,} | {row.training_minutes:.2f} |")
    lines += ["", "*From the original training summaries; training settings differed between configurations.", "",
              f"![Transfer comparison]({link(output / 'transfer_comparison.png')})", "",
              "Macro metrics weight each of the 200 species equally. Macro F1 averages per-species "
              "F1 scores; it is not the harmonic mean of the macro precision and macro recall.", "",
              "## Verification against supplied summaries", ""]
    for model in table.model:
        folder = output / model
        report = json.loads((folder / "metrics_test.json").read_text())
        deltas = report["difference_from_teammate_summary"]
        lines.append(f"- {model}: maximum absolute metric difference = {max(map(abs, deltas.values())):.8g} (metric fractions, not percentages).")
    lines += ["", "Small differences may arise from FP32 versus mixed precision and hardware. "
              "Large differences require checking preprocessing, dataset identity and checkpoint selection.", "",
              "## Confusion analysis", ""]
    for model in table.model:
        folder = output / model
        cm = pd.read_csv(folder / "confusion_test_counts.csv", index_col=0)
        values = cm.to_numpy()
        pairs = [(int(values[i, j]), cm.index[i], cm.columns[j])
                 for i, j in zip(*np.nonzero(values)) if i != j]
        pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
        pd.DataFrame(pairs, columns=["count", "true_class", "predicted_class"]).to_csv(folder / "confused_pairs.csv", index=False)
        lines += [f"### {model}", "", f"![Normalized confusion matrix]({link(folder / 'confusion_test_normalized.png')})", "",
                  "Largest directional error counts (these are not normalized rates):", "",
                  "| True species | Predicted species | Images |", "| --- | --- | ---: |"]
        lines += [f"| {true} | {pred} | {count} |" for count, true, pred in pairs[:5]]
        lines += ["", "Rows in the full matrix represent true species; columns represent predictions. "
                  "The diagonal contains correct predictions. Full counts, normalized values and "
                  "class mappings are saved alongside the figure.", ""]
    lines += ["## Reviewed Grad-CAM observations", "",
              "- Frozen ResNet18, correct image 32: the strongest region overlaps the "
              "Laysan Albatross chest/neck. This is spatially consistent with using bird features, "
              "but does not establish that those features uniquely identify the species.",
              "- Frozen ResNet18, wrong image 62: the predicted-class map peaks at the "
              "bottom-right outside the bird, around background/padding. This suggests possible "
              "context sensitivity in this example; it does not establish a dataset-wide cause.",
              "- Fine-tuned ResNet18, correct image 30: positive evidence overlaps the bird's "
              "body and wings, with some spread into neighboring sky. The prediction is correct "
              "despite relatively low softmax confidence (about 31.7%).",
              "- Fine-tuned ResNet18, wrong image 3: the predicted Sooty Albatross map covers "
              "the head/upper body, while the true Black-footed Albatross map peaks lower near "
              "the body/tail/background. An overlapping bird-region map can accompany an incorrect "
              "species decision; localization alone does not guarantee classification accuracy.",
              "- Fine-tuned ResNet50, correct image 32: the highest region overlaps the "
              "Laysan Albatross bill/neck area, with 77.3% prediction confidence.",
              "- Fine-tuned ResNet50, wrong image 30: the model predicts Western Grebe at "
              "only 13.3% confidence. Both predicted-class and true-class maps have their "
              "strongest hotspot in lower background/padding rather than on the bird, "
              "illustrating a weakly supported, context-sensitive error in this example.", "",
              "Zero maps retained in the selected examples:", ""]
    for model in table.model:
        selected = manifest[manifest.model == model]
        lines.append(f"- {model}: {int(selected.all_zero_heatmap.sum())} of {len(selected)} target-specific maps.")
    lines += ["", "These observations concern selected examples only. They are qualitative "
              "and have not been scored against bounding boxes or segmentation masks.", "",
              "## Grad-CAM example gallery", "",
              "Selection is deterministic: the first five correct and first five wrong predictions "
              "in test order, using different true species within each outcome. This avoids choosing "
              "only visually appealing heatmaps, but is not a random or representative sample of all species. "
              "Wrong predictions include both predicted-class and true-class maps. Ground truth "
              "comes directly from official test metadata.", "",
              "Each figure shows processed input, normalized heatmap and aligned overlay. "
              "Intensity is relative within each map. Grad-CAM indicates positive contribution "
              "to a class score, not segmentation accuracy or proof of causal reasoning. "
              "A zero map indicates no retained positive signal, not a failed prediction.", ""]
    for model in table.model:
        subset = manifest[manifest.model == model]
        lines += [f"### {model}", ""]
        for _, row in subset.iterrows():
            lines += [f"**Image {row.image_index}, {row.outcome}, target: {row.target_type}.** "
                      f"True: {row.true_class}; predicted: {row.predicted_class}; "
                      f"softmax confidence: {row.confidence:.1%}.", "",
                      f"![Grad-CAM example]({link(row.figure)})", ""]
    lines += ["## Interpretation and limits", "",
              "The fine-tuned models can adapt ImageNet features to bird species; the frozen "
              "backbone learns only a new head. Differences also reflect epoch counts, learning "
              "rates, batch sizes and numerical precision, so this is a comparison of completed "
              "configurations rather than a controlled architecture ablation. Test results are "
              "single-run estimates without confidence intervals or repeated training seeds.", "",
              "The scratch-CNN comparison is outside this transfer-only report and remains separate. "
              "No external benchmark or tuning comparison is claimed here.", "",
              "## Reproduction", "", "```powershell",
              "python -m src.evaluation.transfer --checkpoints outputs/runs/transfer_resnet18_frozen_3/best.pt outputs/runs/transfer_resnet18_finetune/best.pt outputs/runs/transfer_resnet50_finetune_4/best.pt",
              "python -m src.evaluation.transfer_report", "```", ""]
    document.write_text("\n".join(lines), encoding="utf-8")
    display = table[["model", "acc", "macro_precision", "macro_recall", "macro_f1", "top5"]].copy()
    for column in display.columns[1:]:
        display[column] = display[column].map(lambda value: f"{value * 100:.2f}%")
    page = ["<!doctype html><html lang='en'><meta charset='utf-8'>",
            "<title>Transfer evaluation results</title><style>body{font-family:system-ui;max-width:1200px;margin:40px auto;padding:0 20px;color:#172033}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%}td,th{padding:12px;border:1px solid #ddd;text-align:left}h2{margin-top:48px}figure{margin:28px 0}figcaption{padding:8px;background:#f1f5f9}a{color:#165dcc}</style>",
            "<h1>Transfer-learning evaluation</h1><p>All three models: 5,794 official test images; FP32 CPU inference, saved normalization, no augmentation.</p>",
            display.to_html(index=False, escape=True),
            "<p>Training settings differ between models; results do not isolate architecture alone. Test scores were recomputed; original validation scores and training costs are in the Markdown report.</p>",
            "<img src='transfer_comparison.png' alt='Transfer-model accuracy and macro F1 comparison'>",
            "<h2>How to read the heatmaps</h2><p>Each image shows input, Grad-CAM and overlay. Maps explain the named class, which can differ from the prediction. Colors show relative positive contribution, not segmentation or causal proof. Zero maps are kept and labeled. Selection: first five correct and five wrong examples with distinct true species per model; this is not a random sample.</p>"]
    for model in table.model:
        page += [f"<h2>{html.escape(model)}</h2>",
                 f"<p><a href='{html.escape(model)}/metrics_test.json'>Metrics and verification</a> | <a href='{html.escape(model)}/confused_pairs.csv'>Most confused pairs</a></p>",
                 f"<img loading='lazy' src='{html.escape(model)}/confusion_test_normalized.png' alt='Normalized confusion matrix'>"]
        for _, row in manifest[manifest.model == model].iterrows():
            relative = Path(os.path.relpath(row.figure, output.resolve())).as_posix()
            caption = f"Image {row.image_index} | {row.outcome} | target: {row.target_type} | True: {row.true_class} | Predicted: {row.predicted_class}"
            page.append(f"<figure><figcaption>{html.escape(caption)}</figcaption><a href='{html.escape(relative)}'><img loading='lazy' src='{html.escape(relative)}' alt='{html.escape(caption)}'></a></figure>")
    page.append("</html>")
    (output / "index.html").write_text("\n".join(page), encoding="utf-8")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/transfer_evaluation")
    parser.add_argument("--document", default="docs/transfer_evaluation_results.md")
    args = parser.parse_args()
    build_report(args.output, args.document)
