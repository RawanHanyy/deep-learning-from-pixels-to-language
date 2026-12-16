"""Colorization benchmark: any number of trained models (V1, V2, V3, V4 ...)
against non-learned baselines and, optionally, open-source colorizers, all on
the SAME grey inputs, the SAME targets and the SAME metric code.

Layers
------
* numpy core  (``evaluate_systems`` etc.): testable without torch
* torch adapter (``run_colorization_benchmark``): loads Rawan's checkpoints
  with ``build_colorization_model`` exactly like ``colorization_audit.py``.

Protocol: models were selected on the validation split. Run ``--split val``
for development and ``--split test`` ONCE for the final numbers.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.colorization_metrics import (
    ChromaBaselines, gray_baseline, paired_comparison, per_image_metrics,
    summarize_metrics,
)

LOWER_IS_BETTER = {"mae": True, "mse": True, "psnr": False, "ssim": False,
                   "ab_rmse": True, "delta_e76": True, "colorfulness_gap": True,
                   "hue_error_deg": True}
HEADLINE = ["mae", "psnr", "ssim", "ab_rmse", "colorfulness_gap"]
Batch = dict  # {"gray": (B,H,W), "target": (B,H,W,3), "index": (B,)}


# ------------------------------------------------------------------ numpy core
def evaluate_systems(batches: Iterable[Batch],
                     predictors: dict[str, Callable[[Batch], np.ndarray]]) -> dict:
    """One pass over the data; every predictor sees identical inputs.

    Returns ``{"index": array, "systems": {name: {metric: array}}}``.
    """
    indices: list = []
    store = {n: {} for n in predictors}
    for batch in batches:
        indices.append(np.asarray(batch["index"]))
        for name, fn in predictors.items():
            pred = np.asarray(fn(batch), dtype=np.float64)
            m = per_image_metrics(pred, batch["target"])
            for k, v in m.items():
                store[name].setdefault(k, []).append(v)
    if not indices:
        raise ValueError("empty data loader")
    return {"index": np.concatenate(indices),
            "systems": {n: {k: np.concatenate(v) for k, v in d.items()}
                        for n, d in store.items()}}


def choose_failures(index, model_metrics: dict, per_group: int = 4) -> list[tuple[str, int]]:
    """Diagnostic groups for the *named* model, deterministic (ties by index).

    * Largest ab error         : worst colour error in CIELab
    * Washed out               : target colourful, prediction much less so
    * Wrong hue                : confident colour of the wrong family
    * Best                     : for contrast
    These are chosen from metrics, so they must not be used to tune the model.
    """
    idx = np.asarray(index)
    order = np.argsort(idx, kind="stable")

    def top(score, reverse=True):
        s = np.asarray(score, dtype=np.float64)[order]
        pick = np.argsort(-s if reverse else s, kind="stable")[:per_group]
        return [int(idx[order][j]) for j in pick]

    cp, ct = model_metrics["colorfulness"], model_metrics["target_colorfulness"]
    colorful = ct > np.median(ct)
    washed = np.where(colorful, (ct - cp) / np.maximum(ct, 1e-6), -np.inf)
    hue = np.where(colorful, model_metrics["hue_error_deg"], -np.inf)
    groups = [("Largest ab error", top(model_metrics["ab_rmse"])),
              ("Washed out", top(washed)),
              ("Wrong hue", top(hue)),
              ("Best", top(model_metrics["ab_rmse"], reverse=False))]
    seen, out = set(), []
    for label, items in groups:
        for i in items:
            if i not in seen:
                seen.add(i)
                out.append((label, i))
    return out


def summarize(result: dict, reference: str, baselines: Iterable[str],
              n_boot: int = 1000) -> dict:
    systems = result["systems"]
    summary = {"n_images": int(len(result["index"])),
               "metrics": {n: summarize_metrics(m, n_boot) for n, m in systems.items()},
               "paired_vs": {}}
    for name in systems:
        for base in baselines:
            if name == base:
                continue
            summary["paired_vs"].setdefault(name, {})[base] = {
                m: paired_comparison(systems[name], systems[base], m, LOWER_IS_BETTER[m], n_boot)
                for m in ("mae", "ssim", "ab_rmse")}
    return summary


def write_tables(result: dict, summary: dict, out: Path) -> None:
    with (out / "colorization_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        names = list(result["systems"])
        metrics = list(next(iter(result["systems"].values())))
        w = csv.writer(f)
        w.writerow(["image_index"] + [f"{n}|{m}" for n in names for m in metrics])
        for r, idx in enumerate(result["index"]):
            w.writerow([int(idx)] + [f"{result['systems'][n][m][r]:.6f}" for n in names for m in metrics])
    with (out / "colorization_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system"] + [f"{m}{s}" for m in HEADLINE for s in ("", "_ci_low", "_ci_high")] + ["psnr_pooled"])
        for n, m in summary["metrics"].items():
            row = [n]
            for k in HEADLINE:
                row += [f"{m[k]['mean']:.5f}", f"{m[k]['ci_low']:.5f}", f"{m[k]['ci_high']:.5f}"]
            w.writerow(row + [f"{m['psnr_pooled']['mean']:.3f}"])


# ----------------------------------------------------------------------- plots
def plot_metric_bars(summary: dict, path) -> None:
    names = list(summary["metrics"])
    fig, axes = plt.subplots(1, len(HEADLINE), figsize=(3.6 * len(HEADLINE), 4.2))
    for ax, k in zip(axes, HEADLINE):
        mean = np.array([summary["metrics"][n][k]["mean"] for n in names])
        lo = np.array([summary["metrics"][n][k]["ci_low"] for n in names])
        hi = np.array([summary["metrics"][n][k]["ci_high"] for n in names])
        ax.bar(range(len(names)), mean, yerr=[mean - lo, hi - mean], color="#4c72b0", capsize=3)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
        arrow = "lower is better" if LOWER_IS_BETTER[k] else "higher is better"
        ax.set_title(f"{k}\n({arrow})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_vs_baseline(result: dict, model: str, baseline: str, path) -> None:
    a, b = result["systems"][model]["ab_rmse"], result["systems"][baseline]["ab_rmse"]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(b, a, s=8, alpha=0.35)
    hi = float(max(a.max(), b.max()))
    ax.plot([0, hi], [0, hi], "k--", lw=1)
    ax.set(xlabel=f"{baseline}: ab RMSE", ylabel=f"{model}: ab RMSE",
           title=f"Colour error per image (below line: {model} better)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(histories: dict[str, Path], path) -> None:
    """Overlay Rawan's ``history.csv`` validation curves for all versions."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, p in histories.items():
        rows = list(csv.DictReader(Path(p).open(encoding="utf-8")))
        ep = [int(r["epoch"]) for r in rows]
        axes[0].plot(ep, [float(r["val_mae"]) for r in rows], label=f"{name} val")
        axes[0].plot(ep, [float(r["train_mae"]) for r in rows], ls=":", label=f"{name} train")
        axes[1].plot(ep, [float(r["val_psnr"]) for r in rows], label=name)
    axes[0].set(xlabel="epoch", ylabel="MAE", title="MAE (dotted = train)")
    axes[1].set(xlabel="epoch", ylabel="PSNR (dB)", title="Validation PSNR")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gallery(samples: list[dict], columns: list[str], path, title: str) -> None:
    """``samples``: [{"label", "gray", "target", "preds": {name: array}}]."""
    n, c = len(samples), len(columns)
    fig, axes = plt.subplots(n, c, figsize=(2.4 * c, 2.5 * n), squeeze=False)
    for r, s in enumerate(samples):
        for k, col in enumerate(columns):
            ax = axes[r, k]
            ax.axis("off")
            if col == "gray":
                ax.imshow(s["gray"], cmap="gray", vmin=0, vmax=1)
            elif col == "target":
                ax.imshow(np.clip(s["target"], 0, 1))
            else:
                ax.imshow(np.clip(s["preds"][col], 0, 1))
            if r == 0:
                ax.set_title({"gray": "Grey input", "target": "Original"}.get(col, col), fontsize=8)
        axes[r, 0].text(-0.05, 0.5, s["label"], transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- torch adapter
def _to_numpy_batches(loader):
    for b in loader:
        yield {"gray": b["gray"][:, 0].numpy().astype(np.float64),
               "target": b["target"].permute(0, 2, 3, 1).numpy().astype(np.float64),
               "index": b["index"].numpy(),
               "input": b["input"]}


def load_model_checkpoint(path, device):
    """Rebuild one of Rawan's colorization models (V1/V2/V3/V4...).

    Returns ``(model, ckpt, label)``. Needs the keys her trainers write:
    model_state, encoder_checkpoint, frozen, decoder_width, size, normalization.
    """
    import torch
    from src.models.colorization import build_colorization_model

    path = Path(path)
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # a newer version may store extra Python objects
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model_state", "encoder_checkpoint", "frozen", "decoder_width", "size", "normalization"):
        if key not in ckpt:
            raise KeyError(f"{path} is missing '{key}' - not a colorization checkpoint "
                           f"written by Rawan's trainers (has: {sorted(ckpt)})")
    model, meta = build_colorization_model(ckpt["encoder_checkpoint"], device=device,
                                           frozen=ckpt["frozen"], decoder_width=ckpt["decoder_width"])
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    label = ckpt.get("experiment") or path.parent.name
    return model, ckpt, label


def make_model_predictor(model, device):
    import torch

    def predict(batch):
        with torch.inference_mode():
            out = model(batch["input"].to(device)).clamp(0, 1)
        return out.permute(0, 2, 3, 1).cpu().numpy()
    return predict


def fit_chroma_baselines(train_loader, n_images: int = 400) -> ChromaBaselines:
    """Fit the content-free baselines on TRAINING targets only."""
    got, seen = [], 0
    for b in train_loader:
        got.append(b["target"].permute(0, 2, 3, 1).numpy())
        seen += len(got[-1])
        if seen >= n_images:
            break
    return ChromaBaselines().fit(np.concatenate(got)[:n_images])


def run_colorization_benchmark(models: dict[str, Path], split_file, output_dir,
                               split: str = "test", device: str | None = None,
                               batch_size: int = 8, num_workers: int = 0,
                               subset: int | None = None, histories: dict | None = None,
                               zhang_repo: str | None = None, zhang_variants=("eccv16",),
                               n_boot: int = 1000, gallery_per_group: int = 4,
                               reference: str | None = None) -> dict:
    """Evaluate ``models`` ({label: best.pt}) + baselines on ``split``."""
    import torch
    from src.data.colorization import load_colorization_loaders

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    loaded = {n: load_model_checkpoint(p, dev) for n, p in models.items()}
    first = next(iter(loaded.values()))[1]
    for n, (_, ck, _) in loaded.items():
        if int(ck["size"]) != int(first["size"]):
            raise ValueError("all models must use the same input size for a fair comparison")
        if ck["normalization"] != first["normalization"]:
            raise ValueError(f"'{n}' uses different input normalisation than the first model; "
                             "grey inputs would differ, so the comparison would not be fair")

    mean, std = first["normalization"]["mean"], first["normalization"]["std"]
    loaders = load_colorization_loaders(split_file, size=int(first["size"]), batch_size=batch_size,
                                        num_workers=num_workers, mean=mean, std=std,
                                        subset=subset, include_test=(split == "test"))
    train_loader, eval_loader = loaders[0], (loaders[2] if split == "test" else loaders[1])

    chroma = fit_chroma_baselines(train_loader)
    predictors: dict = {n: make_model_predictor(m, dev) for n, (m, _, _) in loaded.items()}
    predictors["baseline: grey"] = lambda b: gray_baseline(b["gray"])
    predictors["baseline: mean colour"] = lambda b: chroma.predict_mean_ab(gray_baseline(b["gray"]))
    predictors["baseline: colour by lightness"] = lambda b: chroma.predict_lightness_ab(gray_baseline(b["gray"]))

    if zhang_repo:
        from src.evaluation.colorization_open_baselines import make_zhang_predictor
        for v in zhang_variants:
            predictors[f"open-source: Zhang {v}"] = make_zhang_predictor(zhang_repo, v)

    result = evaluate_systems(_to_numpy_batches(eval_loader), predictors)
    reference = reference or list(models)[-1]
    summary = summarize(result, reference, [n for n in predictors if n.startswith("baseline")], n_boot)
    summary.update({"split": split, "reference_model": reference,
                    "checkpoints": {n: str(p) for n, p in models.items()},
                    "notes": ["Identical grey inputs (BT.601 luma, 224 padded) for every system.",
                              "Padding is included in every metric for every system.",
                              "Zhang et al. models are trained on ImageNet at 256 px and keep the input "
                              "lightness exactly; our models predict RGB. Not an equal-data comparison."]})
    write_tables(result, summary, out)
    (out / "colorization_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_metric_bars(summary, out / "colorization_metrics.png")
    plot_vs_baseline(result, reference, "baseline: grey", out / "colorization_vs_grey.png")
    if histories:
        plot_training_curves(histories, out / "colorization_training_curves.png")

    # failure / success galleries for the reference model
    picks = choose_failures(result["index"], result["systems"][reference], gallery_per_group)
    dataset = eval_loader.dataset
    pos = {int(raw): p for p, raw in enumerate(dataset.indices)}
    columns = ["gray"] + [n for n in predictors if not n.startswith("baseline: mean")
                          and not n.startswith("baseline: colour by")] + ["target"]
    samples = []
    for label, image_index in picks:
        s = dataset[pos[image_index]]
        batch = {"gray": s["gray"][0].numpy()[None].astype(np.float64),
                 "target": s["target"].permute(1, 2, 0).numpy()[None].astype(np.float64),
                 "index": np.array([image_index]), "input": s["input"][None]}
        samples.append({"label": f"{label}\nimage {image_index}", "gray": batch["gray"][0],
                        "target": batch["target"][0],
                        "preds": {n: np.asarray(predictors[n](batch))[0] for n in columns
                                  if n not in ("gray", "target")}})
    (out / "colorization_failure_selection.json").write_text(
        json.dumps([{"group": g, "image_index": i} for g, i in picks], indent=2), encoding="utf-8")
    groups: dict = {}
    for smp, (g, _) in zip(samples, picks):
        groups.setdefault(g, []).append(smp)
    for g, items in groups.items():
        plot_gallery(items, columns, out / f"colorization_gallery_{g.lower().replace(' ', '_')}.png",
                     f"{reference}: {g}")
    return summary
