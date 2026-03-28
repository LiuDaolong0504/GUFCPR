from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler

from .metrics import regression_metrics


@dataclass
class FusionTrainConfig:
    epochs: int = 200
    batch_size: int = 32
    lr: float = 1e-4
    random_state: int = 44
    print_every: int = 20
    use_scheduler: bool = True


def train_torch_model(model, loaders: dict[str, torch.utils.data.DataLoader], cfg: FusionTrainConfig, device: torch.device):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs) if cfg.use_scheduler else None

    train_losses = []
    val_losses = []
    best_val = float("inf")
    best_state = None
    model = model.to(device)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_train = 0.0
        for raw_x, gen_x, y in loaders["train"]:
            raw_x = raw_x.to(device)
            gen_x = gen_x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            pred = model(raw_x, gen_x)
            loss = criterion(pred.view(-1), y.view(-1))
            loss.backward()
            optimizer.step()
            total_train += loss.item()

        if scheduler is not None:
            scheduler.step()

        train_loss = total_train / len(loaders["train"])
        train_losses.append(train_loss)

        model.eval()
        total_val = 0.0
        with torch.no_grad():
            for raw_x, gen_x, y in loaders["val"]:
                pred = model(raw_x.to(device), gen_x.to(device))
                total_val += criterion(pred.view(-1), y.to(device).view(-1)).item()

        val_loss = total_val / len(loaders["val"])
        val_losses.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch == cfg.epochs or epoch % cfg.print_every == 0:
            print(f"Epoch [{epoch}/{cfg.epochs}] Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"train_losses": train_losses, "val_losses": val_losses, "best_val_loss": best_val}


@torch.no_grad()
def predict_torch(model, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true, y_pred = [], []
    for raw_x, gen_x, y in loader:
        pred = model(raw_x.to(device), gen_x.to(device))
        y_true.append(y.detach().cpu().numpy())
        y_pred.append(pred.detach().cpu().numpy())
    return np.concatenate(y_true).reshape(-1), np.concatenate(y_pred).reshape(-1)


def evaluate_splits_torch(model, loaders, device: torch.device) -> tuple[dict, dict]:
    metrics = {}
    predictions = {}
    for split_name in ["train", "val", "test"]:
        y_true, y_pred = predict_torch(model, loaders[split_name], device)
        metrics[split_name] = regression_metrics(y_true, y_pred)
        predictions[split_name] = {"y_true": y_true, "y_pred": y_pred}
    return metrics, predictions


def save_loss_curve(losses: dict, out_path: Path) -> None:
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(losses["train_losses"][5:], label="Train Loss")
    plt.plot(losses["val_losses"][5:], label="Val Loss")
    plt.title("Loss variation curve during training process")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, format="svg", dpi=300, bbox_inches="tight")
    plt.close()


def save_predictions_csv(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    import pandas as pd

    pd.DataFrame({"y_true": y_true.reshape(-1), "y_pred": y_pred.reshape(-1)}).to_csv(out_path, index=False)


def save_metrics_json(metrics_by_split: dict[str, dict[str, float]], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_by_split, f, indent=2, ensure_ascii=False)
