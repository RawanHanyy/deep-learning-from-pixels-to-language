"""Training-curve and run-comparison plots (Matplotlib only)."""

import json
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless (Colab / servers)
import matplotlib.pyplot as plt


def _load(history):
    if isinstance(history, (str, Path)):
        return json.loads(Path(history).read_text())
    return history


def plot_history(history, out_path, title: str = "", best_epoch: Optional[int] = None):
    """Train vs validation loss (left) and accuracy (right)."""
    h = _load(history)
    epochs = [r["epoch"] + 1 for r in h]
    fig, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(12, 4.2))

    ax_l.plot(epochs, [r["train_loss"] for r in h], label="train")
    ax_l.plot(epochs, [r["val_loss"] for r in h], label="validation")
    ax_l.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")

    ax_a.plot(epochs, [r["train_acc"] for r in h], label="train")
    ax_a.plot(epochs, [r["val_acc"] for r in h], label="validation")
    if "val_top5" in h[0]:
        ax_a.plot(epochs, [r["val_top5"] for r in h], "--", label="validation top-5")
    ax_a.set(xlabel="epoch", ylabel="accuracy", title="Accuracy", ylim=(0, 1))

    if best_epoch is not None and best_epoch >= 0:
        for ax in (ax_l, ax_a):
            ax.axvline(best_epoch + 1, color="grey", ls=":", label="best epoch")
    for ax in (ax_l, ax_a):
        ax.grid(alpha=0.3)
        ax.legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_run_comparison(run_dirs: Sequence, out_path, labels: Optional[Sequence] = None):
    """Validation-accuracy curves of several runs + a bar chart of their best."""
    run_dirs = [Path(d) for d in run_dirs]
    labels = list(labels) if labels else [d.name for d in run_dirs]
    fig, (ax_c, ax_b) = plt.subplots(1, 2, figsize=(13, 4.5),
                                     gridspec_kw={"width_ratios": [2, 1]})
    bests = []
    for d, label in zip(run_dirs, labels):
        h = json.loads((d / "history.json").read_text())
        ax_c.plot([r["epoch"] + 1 for r in h], [r["val_acc"] for r in h], label=label)
        bests.append(max(r["val_acc"] for r in h))
    ax_c.set(xlabel="epoch", ylabel="validation accuracy", title="Validation accuracy")
    ax_c.grid(alpha=0.3)
    ax_c.legend(fontsize=8)

    bars = ax_b.barh(labels, bests)
    ax_b.bar_label(bars, labels=[f"{b:.3f}" for b in bests], padding=2)
    ax_b.set(xlabel="best validation accuracy", title="Best per run",
             xlim=(0, max(bests) * 1.15 if bests else 1))
    ax_b.invert_yaxis()
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_search_comparison(grid_csv, random_csv, out_path):
    """Best-so-far validation accuracy vs trial number, and cost in minutes."""
    import pandas as pd

    fig, (ax_c, ax_t) = plt.subplots(1, 2, figsize=(11, 4.2),
                                     gridspec_kw={"width_ratios": [2, 1]})
    totals = {}
    for method, path in (("grid", grid_csv), ("random", random_csv)):
        t = pd.read_csv(path).sort_values("trial")
        ax_c.plot(t["trial"] + 1, t["val_acc"].cummax(), marker="o", ms=3, label=method)
        totals[method] = t["minutes"].sum()
    ax_c.set(xlabel="trial", ylabel="best validation accuracy so far",
             title="Grid vs random search")
    ax_c.grid(alpha=0.3)
    ax_c.legend()
    bars = ax_t.bar(list(totals), list(totals.values()))
    ax_t.bar_label(bars, labels=[f"{v:.0f} min" for v in totals.values()], padding=2)
    ax_t.set(ylabel="total minutes", title="Time spent")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
