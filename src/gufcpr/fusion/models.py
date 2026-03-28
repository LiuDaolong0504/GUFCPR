from __future__ import annotations

import torch
import torch.nn as nn


class ConvSpectrumEncoder(nn.Module):
    def __init__(self, hidden_dim: int, fusion_len: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, hidden_dim // 2, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_dim // 2, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(fusion_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.features(x)
        return self.pool(x)


class AttentionFusionBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, raw_feat: torch.Tensor, gen_feat: torch.Tensor) -> torch.Tensor:
        raw_seq = raw_feat.transpose(1, 2)
        gen_seq = gen_feat.transpose(1, 2)
        attended, _ = self.attn(query=raw_seq, key=gen_seq, value=gen_seq)
        gate = self.gate(torch.cat([raw_seq, attended], dim=-1))
        fused = gate * attended + (1.0 - gate) * raw_seq
        return fused.transpose(1, 2)


class CNNRegressionHead(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        return self.fc(x).view(-1)


class AttentionFusionCNNRegressor(nn.Module):
    def __init__(self, hidden_dim: int = 64, fusion_len: int = 128, num_heads: int = 4):
        super().__init__()
        self.raw_encoder = ConvSpectrumEncoder(hidden_dim=hidden_dim, fusion_len=fusion_len)
        self.gen_encoder = ConvSpectrumEncoder(hidden_dim=hidden_dim, fusion_len=fusion_len)
        self.fusion = AttentionFusionBlock(hidden_dim=hidden_dim, num_heads=num_heads)
        self.head = CNNRegressionHead(hidden_dim=hidden_dim)

    def forward(self, raw_x: torch.Tensor, gen_x: torch.Tensor) -> torch.Tensor:
        raw_feat = self.raw_encoder(raw_x)
        gen_feat = self.gen_encoder(gen_x)
        fused = self.fusion(raw_feat, gen_feat)
        return self.head(fused)
