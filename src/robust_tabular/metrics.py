from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def evaluate(
    task: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    labels: np.ndarray | list[int] | None = None,
) -> dict[str, float]:
    if task not in {"classification", "regression"}:
        raise ValueError(f"Unsupported task: {task}")
    y_true_arr = np.asarray(y_true).ravel()
    y_pred_arr = np.asarray(y_pred).ravel()
    if task == "regression":
        return {
            "rmse": float(mean_squared_error(y_true_arr, y_pred_arr) ** 0.5),
            "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
            "r2": float(r2_score(y_true_arr, y_pred_arr)),
        }
    result = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "f1_macro": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
    }
    if y_score is not None:
        score_arr = np.asarray(y_score)
        if len(np.unique(y_true_arr)) > 1:
            try:
                if score_arr.ndim == 2 and score_arr.shape[1] == 2:
                    result["roc_auc"] = float(roc_auc_score(y_true_arr, score_arr[:, 1]))
                elif score_arr.ndim == 2:
                    result["roc_auc"] = float(
                        roc_auc_score(
                            y_true_arr,
                            score_arr,
                            multi_class="ovr",
                            average="macro",
                            labels=labels,
                        )
                    )
            except ValueError:
                pass
        try:
            result["log_loss"] = float(log_loss(y_true_arr, score_arr, labels=labels))
        except ValueError:
            pass
    return result

