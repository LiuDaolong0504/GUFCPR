from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset


SENSOR_SPECS = {
    "atp8000": {"filename": "ATP8000", "start_col": 2},
    "bruker": {"filename": "Bruker", "start_col": 54},
}


@dataclass
class RegressionSplit:
    sensor: str
    target: str
    train_x: np.ndarray
    val_x: np.ndarray
    test_x: np.ndarray
    train_y: np.ndarray
    val_y: np.ndarray
    test_y: np.ndarray
    train_series: np.ndarray
    val_series: np.ndarray
    test_series: np.ndarray
    feature_axis: np.ndarray
    scaler: StandardScaler


def _load_sensor_df(path: Path, start_col: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    series = df["Series"].to_numpy()
    spectra = df.iloc[:, start_col:].to_numpy(dtype=np.float32)
    axis = np.asarray([float(c) for c in df.columns[start_col:]], dtype=np.float32)
    return series, spectra, axis


def _load_labels(path: Path, target: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    if target not in df.columns:
        raise KeyError(f"Target '{target}' not found in {path.name}. Available: {list(df.columns)}")
    return df["Series"].to_numpy(), df[target].to_numpy(dtype=np.float32)


def load_regression_split(
    project_root: Path,
    sensor: str,
    target: str,
    val_ratio: float = 0.2,
    random_state: int = 44,
) -> RegressionSplit:
    sensor = sensor.lower()
    if sensor not in SENSOR_SPECS:
        raise ValueError(f"Unsupported sensor: {sensor}")

    spec = SENSOR_SPECS[sensor]
    data_root = project_root / "data"
    train_dir = data_root / "trainval"
    test_dir = data_root / "test"

    train_series, train_x_raw, feature_axis = _load_sensor_df(train_dir / f"{spec['filename']}_A-C.csv", spec["start_col"])
    label_series_train, train_y_all = _load_labels(train_dir / "Labels_A-C.csv", target)
    test_series, test_x_raw, _ = _load_sensor_df(test_dir / f"{spec['filename']}_D.csv", spec["start_col"])
    label_series_test, test_y = _load_labels(test_dir / "Labels_D.csv", target)

    if not np.array_equal(train_series, label_series_train):
        raise ValueError("Train sensor and labels Series are not aligned.")
    if not np.array_equal(test_series, label_series_test):
        raise ValueError("Test sensor and labels Series are not aligned.")

    idx_all = np.arange(len(train_x_raw))
    idx_train, idx_val = train_test_split(idx_all, test_size=val_ratio, random_state=random_state, shuffle=True)

    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x_raw[idx_train]).astype(np.float32)
    val_x = scaler.transform(train_x_raw[idx_val]).astype(np.float32)
    test_x = scaler.transform(test_x_raw).astype(np.float32)

    return RegressionSplit(
        sensor=sensor,
        target=target,
        train_x=train_x,
        val_x=val_x,
        test_x=test_x,
        train_y=train_y_all[idx_train],
        val_y=train_y_all[idx_val],
        test_y=test_y,
        train_series=train_series[idx_train],
        val_series=train_series[idx_val],
        test_series=test_series,
        feature_axis=feature_axis,
        scaler=scaler,
    )


def build_torch_loaders(split: RegressionSplit, batch_size: int, device: torch.device) -> dict[str, DataLoader]:
    def make_loader(x: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(y, dtype=torch.float32, device=device),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    return {
        "train": make_loader(split.train_x, split.train_y, shuffle=True),
        "val": make_loader(split.val_x, split.val_y, shuffle=False),
        "test": make_loader(split.test_x, split.test_y, shuffle=False),
    }
