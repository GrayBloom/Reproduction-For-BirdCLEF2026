from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_roc_auc(targets: np.ndarray, predictions: np.ndarray) -> float:
    """Macro ROC-AUC over classes present in both positive and negative form."""
    scores: list[float] = []
    for class_index in range(targets.shape[1]):
        class_target = targets[:, class_index]
        if np.unique(class_target).size < 2:
            continue
        scores.append(
            float(roc_auc_score(class_target, predictions[:, class_index]))
        )
    return float(np.mean(scores)) if scores else float("nan")
