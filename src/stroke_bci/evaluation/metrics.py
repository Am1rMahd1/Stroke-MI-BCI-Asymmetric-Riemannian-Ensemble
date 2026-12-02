from typing import Dict
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, precision_score, recall_score

METRIC_NAMES = ("Acc", "Kappa", "Sens", "Prec", "TrainTime", "InferTime")


def compute_fold_metrics(y_true: np.ndarray, y_pred: np.ndarray, train_time: float, infer_ms: float) -> Dict[str, float]:
    return {
        "Acc": float(accuracy_score(y_true, y_pred)),
        "Kappa": float(cohen_kappa_score(y_true, y_pred)),
        "Sens": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "Prec": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "TrainTime": float(train_time),
        "InferTime": float(infer_ms),
    }