from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout_rate: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetAutoEncoder1D(nn.Module):
    """Parameter-matched 1D U-Net AE baseline aligned with the P2PGAN generator width."""

    def __init__(self):
        super().__init__()
        self.in_conv = DoubleConv(1, 32, dropout_rate=0.0)
        self.down1 = nn.Sequential(nn.MaxPool1d(2), DoubleConv(32, 64, dropout_rate=0.0))
        self.down2 = nn.Sequential(nn.MaxPool1d(2), DoubleConv(64, 128, dropout_rate=0.1))
        self.down3 = nn.Sequential(nn.MaxPool1d(2), DoubleConv(128, 256, dropout_rate=0.1))

        self.bottom = nn.Sequential(
            nn.MaxPool1d(2),
            DoubleConv(256, 512, dropout_rate=0.2),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )

        self.up1 = nn.Sequential(
            DoubleConv(512 + 256, 256),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Dropout(0.1),
        )
        self.up2 = nn.Sequential(
            DoubleConv(256 + 128, 128),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Dropout(0.1),
        )
        self.up3 = nn.Sequential(
            DoubleConv(128 + 64, 64),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )

        self.up_4096_1 = nn.Sequential(
            nn.ConvTranspose1d(64 + 32, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.up_4096_2 = nn.Sequential(
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
        )
        self.up_4096_3 = nn.ConvTranspose1d(16, 1, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x.unsqueeze(1)
        x1 = self.in_conv(x0)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x_bottom = self.bottom(x4)

        u1 = self.up1(torch.cat([x_bottom, x4], dim=1))
        u2 = self.up2(torch.cat([u1, x3], dim=1))
        u3 = self.up3(torch.cat([u2, x2], dim=1))
        y = self.up_4096_1(torch.cat([u3, x1], dim=1))
        y = self.up_4096_2(y)
        y = self.up_4096_3(y)
        return y.squeeze(1)


class MLPMapper(nn.Module):
    def __init__(self, in_dim: int = 512, hidden_dim: int = 1024, out_dim: int = 4096, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CGANUNetGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        base = 16
        self.in_conv = DoubleConv(1, base, dropout_rate=0.0)
        self.down1 = nn.Sequential(nn.MaxPool1d(2), DoubleConv(base, base * 2, dropout_rate=0.0))
        self.down2 = nn.Sequential(nn.MaxPool1d(2), DoubleConv(base * 2, base * 4, dropout_rate=0.1))
        self.down3 = nn.Sequential(nn.MaxPool1d(2), DoubleConv(base * 4, base * 8, dropout_rate=0.1))

        self.bottom = nn.Sequential(
            nn.MaxPool1d(2),
            DoubleConv(base * 8, base * 10, dropout_rate=0.2),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )

        self.up1 = nn.Sequential(
            DoubleConv(base * 10 + base * 8, base * 8),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Dropout(0.1),
        )
        self.up2 = nn.Sequential(
            DoubleConv(base * 8 + base * 4, base * 4),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Dropout(0.1),
        )
        self.up3 = nn.Sequential(
            DoubleConv(base * 4 + base * 2, base * 2),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )

        self.up_4096_1 = nn.Sequential(
            nn.ConvTranspose1d(base * 2 + base, base, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(base),
            nn.ReLU(inplace=True),
        )
        self.up_4096_2 = nn.Sequential(
            nn.ConvTranspose1d(base, 12, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(12),
            nn.ReLU(inplace=True),
        )
        self.up_4096_3 = nn.ConvTranspose1d(12, 1, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x.unsqueeze(1)
        x1 = self.in_conv(x0)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x_bottom = self.bottom(x4)

        u1 = self.up1(torch.cat([x_bottom, x4], dim=1))
        u2 = self.up2(torch.cat([u1, x3], dim=1))
        u3 = self.up3(torch.cat([u2, x2], dim=1))
        u4096_1 = self.up_4096_1(torch.cat([u3, x1], dim=1))
        u4096_2 = self.up_4096_2(u4096_1)
        out = self.up_4096_3(u4096_2)
        return out.squeeze(1)


class ConditionalPatchDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(24, 48, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(48),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(48, 96, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(96),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(96, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(128, 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, condition: torch.Tensor, spectrum: torch.Tensor) -> torch.Tensor:
        cond = condition.unsqueeze(1)
        cond = F.interpolate(cond, size=spectrum.shape[1], mode="linear", align_corners=False)
        target = spectrum.unsqueeze(1)
        pair = torch.cat([cond, target], dim=1)
        return self.net(pair).squeeze(1)
