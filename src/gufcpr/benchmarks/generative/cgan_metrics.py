from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics.pairwise import rbf_kernel


def cosine_diag_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.sum(a * b, axis=1)
    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)
    return float(np.mean(dot / (norm_a * norm_b + 1e-8)))


def compute_mmd(x: np.ndarray, y: np.ndarray, gamma: float = 1e-3, max_samples: int = 500) -> float:
    if x.shape[0] > max_samples:
        x = x[np.random.choice(x.shape[0], max_samples, replace=False)]
    if y.shape[0] > max_samples:
        y = y[np.random.choice(y.shape[0], max_samples, replace=False)]

    kxx = rbf_kernel(x, x, gamma=gamma).mean()
    kyy = rbf_kernel(y, y, gamma=gamma).mean()
    kxy = rbf_kernel(x, y, gamma=gamma).mean()
    return float(kxx + kyy - 2.0 * kxy)


def peak_match_accuracy(real: np.ndarray, fake: np.ndarray, tolerance: int = 5) -> float:
    acc = []
    for r, f in zip(real, fake):
        peaks_r = find_peaks(r)[0]
        peaks_f = find_peaks(f)[0]
        if len(peaks_r) == 0:
            continue
        matched = sum(any(abs(pr - pf) <= tolerance for pf in peaks_f) for pr in peaks_r)
        acc.append(matched / len(peaks_r))
    return float(np.mean(acc)) if acc else 0.0


def evaluate_generation(real: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "MAE": float(mean_absolute_error(real, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(real, pred))),
        "CosineSimilarity": cosine_diag_similarity(real, pred),
        "MMD": compute_mmd(real, pred),
        "PeakMatch": peak_match_accuracy(real, pred),
    }
