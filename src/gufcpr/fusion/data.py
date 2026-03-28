from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


@dataclass
class FusionSplit:
    train_raw_x: np.ndarray
    val_raw_x: np.ndarray
    test_raw_x: np.ndarray
    train_gen_x: np.ndarray
    val_gen_x: np.ndarray
    test_gen_x: np.ndarray
    train_y: np.ndarray
    val_y: np.ndarray
    test_y: np.ndarray


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Series" not in df.columns:
        raise KeyError(f"{path} missing Series column")
    return df


def _align_modalities(raw_df: pd.DataFrame, gen_df: pd.DataFrame, label_df: pd.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    merged = raw_df.merge(gen_df, on="Series", suffixes=("_raw", "_gen")).merge(label_df[["Series", target]], on="Series")
    raw_cols = raw_df.columns[2:]
    gen_cols = [c for c in gen_df.columns if c != "Series"]
    raw_x = merged[raw_cols].to_numpy(dtype=np.float32)
    gen_x = merged[gen_cols].to_numpy(dtype=np.float32)
    y = merged[target].to_numpy(dtype=np.float32).reshape(-1)
    return raw_x, gen_x, y


def load_fusion_split(
    project_root: Path,
    target: str,
    generated_train_path: Path,
    generated_test_path: Path,
    val_ratio: float = 0.2,
    random_state: int = 44,
) -> FusionSplit:
    data_root = project_root / "data"
    raw_train_df = _read_csv(data_root / "trainval" / "ATP8000_A-C.csv")
    raw_test_df = _read_csv(data_root / "test" / "ATP8000_D.csv")
    labels_train_df = _read_csv(data_root / "trainval" / "Labels_A-C.csv")
    labels_test_df = _read_csv(data_root / "test" / "Labels_D.csv")
    gen_train_df = _read_csv(generated_train_path)
    gen_test_df = _read_csv(generated_test_path)

    train_raw_x, train_gen_x, train_y = _align_modalities(raw_train_df, gen_train_df, labels_train_df, target)
    test_raw_x, test_gen_x, test_y = _align_modalities(raw_test_df, gen_test_df, labels_test_df, target)

    indices = np.arange(len(train_y))
    train_idx, val_idx = train_test_split(indices, test_size=val_ratio, random_state=random_state, shuffle=True)

    return FusionSplit(
        train_raw_x=train_raw_x[train_idx],
        val_raw_x=train_raw_x[val_idx],
        test_raw_x=test_raw_x,
        train_gen_x=train_gen_x[train_idx],
        val_gen_x=train_gen_x[val_idx],
        test_gen_x=test_gen_x,
        train_y=train_y[train_idx],
        val_y=train_y[val_idx],
        test_y=test_y,
    )


class FusionDataset(Dataset):
    def __init__(self, raw_x: np.ndarray, gen_x: np.ndarray, y: np.ndarray):
        self.raw_x = raw_x
        self.gen_x = gen_x
        self.y = y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.raw_x[idx], dtype=torch.float32),
            torch.tensor(self.gen_x[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


def build_torch_loaders(split: FusionSplit, batch_size: int, device: torch.device) -> dict[str, DataLoader]:
    del device
    return {
        "train": DataLoader(FusionDataset(split.train_raw_x, split.train_gen_x, split.train_y), batch_size=batch_size, shuffle=True),
        "val": DataLoader(FusionDataset(split.val_raw_x, split.val_gen_x, split.val_y), batch_size=batch_size, shuffle=False),
        "test": DataLoader(FusionDataset(split.test_raw_x, split.test_gen_x, split.test_y), batch_size=batch_size, shuffle=False),
    }
