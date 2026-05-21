"""Classification metrics: accuracy, F1, MCC.

Thin wrapper over scikit-learn so the training loop is metric-library-agnostic.
Centralizes the "binary vs macro" averaging choice — MNLI is 3-class so it
needs macro, every other GLUE split we use is binary.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def compute_classification_metrics(
    preds: Sequence[int],
    labels: Sequence[int],
) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

    preds = np.asarray(preds)
    labels = np.asarray(labels)
    num_classes = int(max(labels.max(), preds.max())) + 1
    average = "binary" if num_classes <= 2 else "macro"

    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average=average, zero_division=0)),
        "matthews": float(matthews_corrcoef(labels, preds)),
    }
