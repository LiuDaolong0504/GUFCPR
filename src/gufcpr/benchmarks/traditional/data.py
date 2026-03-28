from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class TraditionalSplit:
    train_series: np.ndarray
    test_series: np.ndarray
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    y_axis: np.ndarray


def _read_csv(path: Path, start_col: int):
    df = pd.read_csv(path)
    series = df["Series"].to_numpy()
    spectra = df.iloc[:, start_col:].to_numpy(dtype=np.float32)
    axis = np.asarray([float(c) for c in df.columns[start_col:]], dtype=np.float32)
    return series, spectra, axis


def _resample_to_len(spectra: np.ndarray, target_len: int) -> np.ndarray:
    old_len = spectra.shape[1]
    if old_len == target_len:
        return spectra.copy()

    x_old = np.linspace(0.0, 1.0, old_len, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.empty((spectra.shape[0], target_len), dtype=np.float32)
    for i in range(spectra.shape[0]):
        out[i] = np.interp(x_new, x_old, spectra[i])
    return out


def load_split(project_root: Path, target_len: int) -> TraditionalSplit:
    train_dir = project_root / "01_RawData" / "trainval"
    test_dir = project_root / "01_RawData" / "test"

    tr_series_x, tr_x_raw, _ = _read_csv(train_dir / "ATP8000_A-C.csv", start_col=2)
    tr_series_y, tr_y_raw, tr_y_axis = _read_csv(train_dir / "Bruker_A-C.csv", start_col=54)

    te_series_x, te_x_raw, _ = _read_csv(test_dir / "ATP8000_D.csv", start_col=2)
    te_series_y, te_y_raw, _ = _read_csv(test_dir / "Bruker_D.csv", start_col=54)

    if not np.array_equal(tr_series_x, tr_series_y):
        raise ValueError("Train Series mismatch")
    if not np.array_equal(te_series_x, te_series_y):
        raise ValueError("Test Series mismatch")

    tr_x = _resample_to_len(tr_x_raw, target_len)
    te_x = _resample_to_len(te_x_raw, target_len)
    tr_y = _resample_to_len(tr_y_raw, target_len)
    te_y = _resample_to_len(te_y_raw, target_len)

    y_axis = np.interp(
        np.linspace(0.0, 1.0, target_len),
        np.linspace(0.0, 1.0, len(tr_y_axis)),
        tr_y_axis,
    ).astype(np.float32)

    return TraditionalSplit(
        train_series=tr_series_x,
        test_series=te_series_x,
        x_train=tr_x,
        y_train=tr_y,
        x_test=te_x,
        y_test=te_y,
        y_axis=y_axis,
    )


def save_generated_csv(series: np.ndarray, axis: np.ndarray, spectra: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["Series"] + [f"{v:.6f}" for v in axis]
    data = np.column_stack([series, spectra])
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(out_path, index=False)
