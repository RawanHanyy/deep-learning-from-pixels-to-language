"""Save labeled confusion counts and row-normalized classification plots."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_confusion_outputs(matrix, class_names, output_dir, split):
    """Rows are true classes; columns are predictions. Empty rows normalize to zero.

    Large plots use class indices; the CSV and class mapping preserve all names.
    Returns paths to the saved artifacts.
    """
    matrix = np.asarray(matrix)
    names = list(class_names)
    if not names or matrix.shape != (len(names), len(names)):
        raise ValueError("Matrix shape must match the nonempty class-name list")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Confusion counts must be finite and nonnegative")
    if split not in {"val", "test"}:
        raise ValueError("Split must be val or test")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)
    paths = {}
    for key, values in (("counts", matrix), ("normalized", normalized)):
        csv_path = output_dir / f"confusion_{split}_{key}.csv"
        frame = pd.DataFrame(values, index=names, columns=names)
        frame.index.name = "true_class"
        frame.to_csv(csv_path, encoding="utf-8")
        fig, ax = plt.subplots(figsize=(12, 10))
        try:
            image = ax.imshow(values, cmap="Blues", vmin=0,
                              vmax=1 if key == "normalized" else None)
            title = f"{split.capitalize()} confusion matrix - {key}"
            if len(names) <= 30:
                ax.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
                ax.set_yticks(range(len(names)), names, fontsize=8)
            else:
                title += " (class indices; see class mapping CSV)"
                ticks = np.unique(np.linspace(0, len(names) - 1, 15, dtype=int))
                ax.set_xticks(ticks)
                ax.set_yticks(ticks)
            ax.set(title=title, xlabel="Predicted class", ylabel="True class")
            fig.colorbar(image, ax=ax, label="Fraction within true class" if key == "normalized" else "Image count")
            fig.tight_layout()
            png_path = csv_path.with_suffix(".png")
            fig.savefig(png_path, dpi=150)
        finally:
            plt.close(fig)
        paths[f"{key}_csv"] = str(csv_path)
        paths[f"{key}_plot"] = str(png_path)
    mapping = output_dir / f"classes_{split}.csv"
    pd.DataFrame({"class_index": range(len(names)), "class_name": names}).to_csv(mapping, index=False)
    paths["class_mapping"] = str(mapping)
    return paths
