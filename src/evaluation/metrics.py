"""Classification metrics beyond accuracy (numpy only, no sklearn needed).

* accuracy          : fraction of images whose top-1 class is right.
* macro precision   : per class, TP / (TP + FP), then averaged over classes.
* macro recall      : per class, TP / (TP + FN), then averaged over classes.
* macro F1          : per class harmonic mean of precision and recall, averaged.

"Macro" gives every one of the 200 species the same weight, so a model that
only does well on easy species cannot hide behind the overall accuracy.
A class that is never predicted gets precision 0 (sklearn's ``zero_division=0``).
"""

import numpy as np


def confusion_matrix(labels, preds, num_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    flat = labels * num_classes + preds
    return np.bincount(flat, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def macro_precision_recall_f1(labels, preds, num_classes: int) -> dict:
    cm = confusion_matrix(labels, preds, num_classes).astype(np.float64)
    tp = np.diag(cm)
    predicted = cm.sum(axis=0)   # TP + FP
    actual = cm.sum(axis=1)      # TP + FN
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
    }
