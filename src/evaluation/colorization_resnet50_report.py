"""Validation figures and reproducible evidence for Rawan's ResNet50 notebooks."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.evaluation.colorization_resnet50_comparison import FIXED_IDS, VERSIONS
from src.training.colorization_resnet50 import pre

COLORS = ["#24528d", "#b54f16", "#7b4e94", "#007867"]
HISTORICAL = pre.ROOT / "outputs/colorization/comparison_v1_v4"


def read_history(path, version):
    """Keep full float precision when identifying the first minimum."""
    frame = pd.read_csv(path / "history.csv", converters={"val_mae": float})
    if frame.epoch.tolist() != list(range(1, 16)) or not np.isfinite(frame.values).all():
        raise ValueError("Incomplete or non-finite history")
    if version == "v1":
        for split in ("train", "val"):
            frame[f"{split}_loss"] = frame[f"{split}_mae"] + 0.2 * frame[f"{split}_mse"]
    return frame.set_index("epoch")


def learning_curves(frame, version):
    best = frame.val_mae.idxmin()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, metric, title in zip(axes, ["loss", "mae", "psnr"],
                                 ["Training objective", "RGB MAE", "Pooled PSNR (dB)"]):
        for split, color in zip(["train", "val"], COLORS):
            ax.plot(frame.index, frame[f"{split}_{metric}"], ".-", label=split, color=color)
        ax.axvline(best, color="#394050", ls=":", lw=1, label=f"Selected epoch {best}")
        ax.set(title=title, xlabel="Epoch", xticks=[1, 5, 10, 15])
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"ResNet50  |  {version.upper()}", fontweight="bold")
    return fig


@torch.inference_mode()
def examples(model, dataset, ids, device="cuda"):
    batch = [dataset[dataset.indices.index(i)] for i in ids]
    images = {name: torch.stack([s[name] for s in batch]) for name in ("gray", "target")}
    pred = model(torch.stack([s["input"] for s in batch]).to(device)).cpu()
    if (pred.shape != images["target"].shape or not torch.isfinite(pred).all()
            or pred.min() < 0 or pred.max() > 1):
        raise ValueError("Expected finite RGB images in [0, 1]")
    return {"gray": images["gray"], "prediction": pred, "target": images["target"]}


def gallery(images, ids, labels=None):
    """One image ID per row, the same pixel scale in every column."""
    columns = list(images)
    fig, axes = plt.subplots(len(ids), len(columns), squeeze=False,
                             figsize=(2.16 * len(columns), 2.12 * len(ids) + .5))
    for i, idx in enumerate(ids):
        for j, key in enumerate(columns):
            ax = axes[i, j]
            pixels = images[key][i].expand(3, -1, -1).permute(1, 2, 0).clamp(0, 1)
            ax.imshow(pixels)
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(key.upper() if key in VERSIONS else key.title())
            if j == 0:
                ax.set_ylabel(str(idx) if labels is None else labels[i], fontsize=9)
    fig.tight_layout(pad=.5, w_pad=.2, h_pad=.25)
    return fig


def read_audit(path, version):
    folder = path / f"audit_{version}"
    summary = json.loads((folder / "validation_summary.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(folder / "validation_per_image.csv")
    history = read_history(path, version)
    selected = history.val_mae.idxmin()
    if (rows.image_index.tolist() != pre.verify_split(pre.ROOT / pre.SPLIT)[1]
            or not np.isfinite(rows.values).all() or summary["n_validation_images"] != 800
            or Path(summary["checkpoint"]).name != "best.pt"
            or Path(summary["checkpoint"]).parent.name != path.name
            or summary["checkpoint_epoch"] != selected
            or abs(rows.model_mae.mean() - history.loc[selected, "val_mae"]) > 2e-6
            or abs(rows.model_mae.mean() - summary["model"]["mae"]) > 1e-10
            or abs(-10 * np.log10(rows.model_mse.mean()) - history.loc[selected, "val_psnr"]) > 1e-4):
        raise ValueError(f"Audit differs from selected checkpoint or validation split for {version}")
    return summary, rows


def historical_changes(table):
    """Keep historical metrics separate from the corrected ranking."""
    old = pd.read_csv(HISTORICAL / "all_versions_validation_metrics.csv")
    old.index = old.version.str.lower()
    current = pd.DataFrame(table).set_index("version")
    out = pd.DataFrame(index=pd.Index(VERSIONS, name="version"))
    out["batch18"] = [8, 8, 4, 4]
    out["batch50"] = current.train_batch
    out["mae18"], out["mae50"] = old.RGB_MAE, current.rgb_mae
    out["delta_mae"] = out.mae50 - out.mae18
    out["absolute_mae_difference"] = out.delta_mae.abs()
    out["mae_change_pct"] = 100 * out.delta_mae / out.mae18
    out["pooled_db18"], out["pooled_db50"] = old.pooled_PSNR_dB, current.pooled_psnr_db
    out["delta_db"] = out.pooled_db50 - out.pooled_db18
    out["absolute_db_difference"] = out.delta_db.abs()
    out["range18"], out["range50"] = old.pred_channel_range, current.channel_range
    if not np.isfinite(out.values).all():
        raise ValueError("Missing or invalid corresponding version")
    return out


def comparison_plot(table, paired, reference):
    frame = pd.DataFrame(table).set_index("version").loc[list(VERSIONS)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    y = np.arange(4)
    for ax, metric, title, limit, label in [
        (axes[0], "rgb_mae", "Validation RGB MAE", reference.gray_mae.mean(), "Gray"),
        (axes[1], "channel_range", "Mean RGB channel range",
         reference.target_channel_range.mean(), "Target")
    ]:
        ax.scatter(frame[metric], y, color=COLORS, s=60)
        ax.axvline(limit, color="#394050", lw=1.3, ls="--", label=f"{label}  {limit:.4f}")
        ax.legend(loc="lower right", fontsize=9)
        ax.set(title=title, yticks=y, yticklabels=frame.index.str.upper(), ylim=(4, -.5))
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", alpha=.2)
    ax = axes[2]
    ax.axvline(0, color="#394050", ls="--", lw=1)
    for i, row in enumerate(paired, 1):
        ax.plot([row["low"], row["high"]], [i, i], color=COLORS[i], lw=2)
        ax.scatter(row["mean_delta_mae"], i, color=COLORS[i], s=50)
    ax.set(title="Paired MAE difference vs V1", xlabel="Negative favors the variant",
           yticks=y[1:], yticklabels=["V2", "V3", "V4"], ylim=(3.5, .5))
    ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("ResNet50   |   800 validation images   ·   95% paired bootstrap intervals",
                 fontweight="bold")
    return fig


def save_comparison(folder, paths, table, paired, rows, images):
    """Write a new directory only after matching all four independent audits."""
    reference = pd.DataFrame(rows["v1"])
    differences = reference[["image_index", "gray_mae", "target_channel_range"]].copy()
    identities = {}
    for v in VERSIONS:
        _, audit = read_audit(paths[v], v)
        current = pd.DataFrame(rows[v])
        np.testing.assert_array_equal(audit.image_index, current.image_index)
        np.testing.assert_allclose(audit.values, current.values, rtol=0, atol=2e-6)
        differences[f"{v}_mae"] = current.model_mae
        if v != "v1":
            differences[f"{v}_minus_v1"] = current.model_mae - reference.model_mae
        manifest = json.loads((paths[v] / "manifest.json").read_text(encoding="utf-8"))
        identities[v] = dict(checkpoint=manifest["provenance"]["output"] + "/best.pt",
                             sha256=manifest["best_sha256"], epoch=manifest["best_epoch"],
                             run_id=paths[v].name, mlflow_id=manifest["provenance"]["mlflow_run_id"])
    winner = min(table, key=lambda r: r["rgb_mae"])
    summary = dict(selected=winner["version"], metrics=winner, runs=identities,
                   rule="Lowest RGB MAE across 800 held-out CUB_train images",
                   gray_mae=reference.gray_mae.mean(),
                   gray_pooled_psnr_db=-10 * np.log10(reference.gray_mse.mean()),
                   gray_mean_image_psnr_db=reference.gray_psnr_db.mean(),
                   target_range=reference.target_channel_range.mean(),
                   gallery_ids=FIXED_IDS, bootstrap_resamples=2000, seed=42,
                   interval="95% percentile, paired by image, variant minus V1")
    folder.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(table).to_csv(folder / "all_versions_validation_metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(folder / "paired_vs_v1.csv", index=False)
    differences.to_csv(folder / "paired_per_image.csv", index=False)
    historical_changes(table).to_csv(folder / "historical_vs_corrected.csv")
    for v in VERSIONS:
        pd.DataFrame(rows[v]).nlargest(4, "model_mae").to_csv(folder / f"{v}_largest_errors.csv", index=False)
    for fig, name in [(comparison_plot(table, paired, reference), "validation_comparison"),
                      (gallery(images, FIXED_IDS), "same_images_v1_v2_v3_v4")]:
        fig.savefig(folder / f"{name}.png", dpi=140)
        plt.close(fig)
    (folder / "validation_model_selection.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary
