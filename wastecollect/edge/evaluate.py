"""Evaluation helpers for the edge classifier, kept torch-free and ONNX-friendly.

``data.py`` already provides macro_f1 and confusion; this module adds the two views
reported in README section 4 (per-class recall and top-k accuracy) and a single
``summarise`` entry point used by both the training report and the quantisation script.

All functions accept plain numpy arrays / Python lists so they can be tested without
torch, without the TrashNet images and without an edge device.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .data import CLASSES, confusion, macro_f1


def per_class_recall(y_true: Sequence[int], y_pred: Sequence[int],
                     n_classes: int = len(CLASSES)) -> dict[str, float]:
    """Recall per class, keyed by the fixed class names (zero when a class is absent)."""
    m = np.asarray(confusion(y_true, y_pred, n_classes), dtype=np.int64)
    denom = m.sum(axis=1)
    names = CLASSES[:n_classes] if n_classes <= len(CLASSES) else [str(i) for i in range(n_classes)]
    return {name: (float(m[k, k] / denom[k]) if denom[k] else 0.0) for k, name in enumerate(names)}


def topk_accuracy(logits: np.ndarray, y_true: Sequence[int], k: int = 3) -> float:
    """Top-k accuracy from (n, classes) logits; uses stable argpartition, no softmax needed."""
    z = np.asarray(logits)
    y = np.asarray(list(y_true), dtype=np.int64)
    if z.ndim != 2 or z.shape[0] != len(y) or not 1 <= k <= z.shape[1]:
        raise ValueError("logits must be (n, classes) and 1 <= k <= classes")
    top = np.argpartition(-z, k - 1, axis=1)[:, :k]
    return float(np.mean(np.any(top == y[:, None], axis=1)))


def summarise(y_true: Sequence[int], y_pred: Sequence[int],
              n_classes: int = len(CLASSES)) -> dict[str, object]:
    """The three reported metrics plus their raw confusion matrix, from predictions only."""
    y = list(y_true)
    p = list(y_pred)
    correct = sum(int(a == b) for a, b in zip(y, p))
    matrix = confusion(y, p, n_classes)
    return {
        "accuracy": correct / len(y) if y else 0.0,
        "macro_f1": macro_f1(np.asarray(y), np.asarray(p), n_classes),
        "per_class_recall": per_class_recall(y, p, n_classes),
        "confusion": matrix,
    }
