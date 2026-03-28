import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from dataclasses import dataclass


@dataclass
class DataBundle:
    bruker_spectra: pd.DataFrame
    atp_spectra: pd.DataFrame
    labels: pd.DataFrame
    bruker_wavenumber: list
    atp_wavelength: list


def load_data(atp_path, bruker_path, labels_path):
    """加载并校验三表对齐关系。"""
    bruker_df = pd.read_csv(bruker_path)
    atp_df = pd.read_csv(atp_path)
    labels_df = pd.read_csv(labels_path)

    for name, df in [("Bruker", bruker_df), ("ATP8000", atp_df), ("Labels", labels_df)]:
        if "Series" not in df.columns:
            raise KeyError(f"{name}.csv 缺少 Series 列。")

    if not atp_df["Series"].equals(bruker_df["Series"]) or not atp_df["Series"].equals(labels_df["Series"]):
        raise ValueError("三个文件的 Series 列顺序不一致，请先对齐。")

    bruker_spectra = bruker_df.iloc[:, 54:]
    atp_spectra = atp_df.iloc[:, 2:]
    labels = labels_df.iloc[:, 2:]
    bruker_wavenumber = [float(col) for col in bruker_spectra.columns]
    atp_wavelength = [float(col) for col in atp_spectra.columns]

    return DataBundle(
        bruker_spectra,
        atp_spectra,
        labels,
        bruker_wavenumber,
        atp_wavelength,
    )


class SpectraDataset(Dataset):
    """按样本返回 (ATP8000, Bruker) 光谱对。"""

    def __init__(self, atp_data: np.ndarray, bruker_data: np.ndarray):
        self.atp_data = atp_data
        self.bruker_data = bruker_data

    def __len__(self):
        return len(self.atp_data)

    def __getitem__(self, idx):
        x = torch.tensor(self.atp_data[idx], dtype=torch.float32)
        y = torch.tensor(self.bruker_data[idx], dtype=torch.float32)
        return x, y


def build_dataloader(atp_train: np.ndarray, bruker_train: np.ndarray, batch_size=32):
    dataset = SpectraDataset(atp_train, bruker_train)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


# # 测试DataLoader
# for batch_idx, (x_batch, y_batch) in enumerate(spectra_loader):
#     print(f"批次 {batch_idx}:")
#     print(f"  x形状: {x_batch.shape}")  # 应为 torch.Size([32, 10])
#     print(f"  y形状: {y_batch.shape}")  # 应为 torch.Size([32, 20])
#     print(f"  x类型: {x_batch.dtype}")  # 应为 torch.float32
#     print(f"  y类型: {y_batch.dtype}")  # 应为 torch.float32
#     break