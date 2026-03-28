from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class SpectraSplit:
    train_series: np.ndarray
    test_series: np.ndarray
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    x_axis: np.ndarray
    y_axis: np.ndarray


def _read_spectra(path: Path, start_col: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    if "Series" not in df.columns:
        raise KeyError(f"{path} missing Series column")
    series = df["Series"].to_numpy()
    spectra = df.iloc[:, start_col:].to_numpy(dtype=np.float32)
    axis = np.asarray([float(c) for c in df.columns[start_col:]], dtype=np.float32)
    return series, spectra, axis


def load_default_split(project_root: Path) -> SpectraSplit:
    train_dir = project_root / "01_RawData" / "trainval"
    test_dir = project_root / "01_RawData" / "test"

    train_series_x, x_train, x_axis = _read_spectra(train_dir / "ATP8000_A-C.csv", start_col=2)
    train_series_y, y_train, y_axis = _read_spectra(train_dir / "Bruker_A-C.csv", start_col=54)
    test_series_x, x_test, _ = _read_spectra(test_dir / "ATP8000_D.csv", start_col=2)
    test_series_y, y_test, _ = _read_spectra(test_dir / "Bruker_D.csv", start_col=54)

    if not np.array_equal(train_series_x, train_series_y):
        raise ValueError("Train ATP/Bruker Series are not aligned")
    if not np.array_equal(test_series_x, test_series_y):
        raise ValueError("Test ATP/Bruker Series are not aligned")

    return SpectraSplit(
        train_series=train_series_x,
        test_series=test_series_x,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        x_axis=x_axis,
        y_axis=y_axis,
    )


def save_generated_csv(series: np.ndarray, axis: np.ndarray, spectra: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["Series"] + [f"{v:.6f}" for v in axis]
    data = np.column_stack([series, spectra])
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(out_path, index=False)
