from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def derivative_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    dy_pred = y_pred[:, 1:] - y_pred[:, :-1]
    dy_true = y_true[:, 1:] - y_true[:, :-1]
    return F.l1_loss(dy_pred, dy_true)


@dataclass
class TorchTrainConfig:
    epochs: int = 400
    batch_size: int = 32
    lr: float = 1e-4
    lambda_l1: float = 1.0
    lambda_derivative: float = 0.0
    print_every: int = 50


def _build_loader(x: np.ndarray, y: np.ndarray, batch_size: int) -> DataLoader:
    tx = torch.tensor(x, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    ds = TensorDataset(tx, ty)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def train_torch_mapper(model: nn.Module, cfg: TorchTrainConfig, x_train: np.ndarray, y_train: np.ndarray, device: torch.device) -> list[float]:
    loader = _build_loader(x_train, y_train, batch_size=cfg.batch_size)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    losses = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            pred = model(xb)
            loss = cfg.lambda_l1 * F.l1_loss(pred, yb)
            if cfg.lambda_derivative > 0:
                loss = loss + cfg.lambda_derivative * derivative_loss(pred, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg = epoch_loss / len(loader)
        losses.append(avg)
        if epoch == 1 or epoch % cfg.print_every == 0 or epoch == cfg.epochs:
            print(f"Epoch {epoch}/{cfg.epochs} - train_loss={avg:.6f}")

    return losses


@torch.no_grad()
def predict_torch(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    model.to(device)
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.tensor(x[i:i + batch_size], dtype=torch.float32, device=device)
        yb = model(xb).cpu().numpy()
        out.append(yb)
    return np.concatenate(out, axis=0)
