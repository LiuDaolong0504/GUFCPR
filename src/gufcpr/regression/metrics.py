from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import r2_score


def calculate_rpiq(y_true: np.ndarray, rmse: float) -> float:
    iqr = np.percentile(y_true, 75) - np.percentile(y_true, 25)
    return float(iqr / (rmse + 1e-12))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2 = float(r2_score(y_true, y_pred))
    pearson_r = float(pearsonr(y_true, y_pred)[0]) if len(y_true) > 1 else float("nan")
    rpiq = calculate_rpiq(y_true, rmse)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return {
        "RMSE": rmse,
        "R2": r2,
        "PearsonR": pearson_r,
        "RPIQ": rpiq,
        "MAE": mae,
    }
