from __future__ import annotations

import torch
import torch.nn as nn


class CNNRegressor(nn.Module):
    def __init__(self, input_len: int, *, strided: bool = False):
        super().__init__()
        if strided:
            self.conv = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv1d(256, 512, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=7),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=5),
                nn.ReLU(),
                nn.Conv1d(64, 128, kernel_size=5),
                nn.ReLU(),
                nn.Conv1d(128, 256, kernel_size=3),
                nn.ReLU(),
                nn.Conv1d(256, 512, kernel_size=3),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
            )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_len)
            conv_out = self.conv(dummy)
            self.flat_dim = conv_out.view(1, -1).size(1)

        self.fc = nn.Sequential(
            nn.Linear(self.flat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class AttentionFusion(nn.Module):
    def __init__(self, input_dim1: int, input_dim2: int, fused_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim1, fused_dim)
        self.fc2 = nn.Linear(input_dim2, fused_dim)
        self.attention_f1 = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.Tanh(),
            nn.Linear(fused_dim, 1),
        )
        self.attention_f2 = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.Tanh(),
            nn.Linear(fused_dim, 1),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        f1 = self.fc1(x1)
        f2 = self.fc2(x2)
        score_f1 = self.attention_f1(f1)
        score_f2 = self.attention_f2(f2)
        weights = torch.softmax(torch.cat([score_f1, score_f2], dim=1), dim=1)
        return weights[:, 0:1] * f1 + weights[:, 1:2] * f2


class ConcatFusion(nn.Module):
    def __init__(self, input_dim1: int, input_dim2: int, fused_dim: int):
        super().__init__()
        self.fused_layer = nn.Linear(input_dim1 + input_dim2, fused_dim)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([x1, x2], dim=1)
        return self.fused_layer(fused)


class TwoBranchFusion(nn.Module):
    def __init__(self, input_dim1: int, input_dim2: int, hidden_dim: int, fused_dim: int):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Linear(input_dim1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, fused_dim),
        )
        self.branch2 = nn.Sequential(
            nn.Linear(input_dim2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, fused_dim),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        f1 = self.branch1(x1)
        f2 = self.branch2(x2)
        return torch.cat([f1, f2], dim=1)


class CrossGatingFusion(nn.Module):
    def __init__(self, input_dim1: int, input_dim2: int, fused_dim: int):
        super().__init__()
        self.encode1 = nn.Linear(input_dim1, fused_dim)
        self.encode2 = nn.Linear(input_dim2, fused_dim)
        self.gate1 = nn.Sequential(nn.Linear(fused_dim, fused_dim), nn.Sigmoid())
        self.gate2 = nn.Sequential(nn.Linear(fused_dim, fused_dim), nn.Sigmoid())

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        f1 = self.encode1(x1)
        f2 = self.encode2(x2)
        g1 = self.gate1(f2)
        g2 = self.gate2(f1)
        return f1 * g1 + f2 * g2


class SelfAttentionFusion(nn.Module):
    def __init__(self, input_dim1: int, input_dim2: int, embed_dim: int = 1024, num_heads: int = 4):
        super().__init__()
        self.proj1 = nn.Linear(input_dim1, embed_dim)
        self.proj2 = nn.Linear(input_dim2, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        f1 = self.proj1(x1)
        f2 = self.proj2(x2)
        x_cat = torch.stack([f1, f2], dim=1)
        attn_out, _ = self.attn(x_cat, x_cat, x_cat)
        return attn_out.mean(dim=1)


class CrossAttentionFusion(nn.Module):
    def __init__(
        self,
        input_dim1: int,
        input_dim2: int,
        fused_dim: int = 1024,
        token_dim: int = 128,
        num_tokens: int = 8,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.tokenizer1 = nn.Sequential(
            nn.Linear(input_dim1, fused_dim),
            nn.ReLU(),
            nn.Linear(fused_dim, num_tokens * token_dim),
        )
        self.tokenizer2 = nn.Sequential(
            nn.Linear(input_dim2, fused_dim),
            nn.ReLU(),
            nn.Linear(fused_dim, num_tokens * token_dim),
        )
        self.cross_attn_12 = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn_21 = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(token_dim)
        self.norm2 = nn.LayerNorm(token_dim)
        self.fuse = nn.Sequential(
            nn.Linear(num_tokens * token_dim * 2, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, fused_dim),
        )
        self.out_norm = nn.LayerNorm(fused_dim)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch_size = x1.size(0)
        t1 = self.tokenizer1(x1).view(batch_size, self.num_tokens, self.token_dim)
        t2 = self.tokenizer2(x2).view(batch_size, self.num_tokens, self.token_dim)
        attn_12, _ = self.cross_attn_12(t1, t2, t2)
        attn_21, _ = self.cross_attn_21(t2, t1, t1)
        t1 = self.norm1(t1 + attn_12)
        t2 = self.norm2(t2 + attn_21)
        fused = torch.cat([t1.flatten(1), t2.flatten(1)], dim=1)
        return self.out_norm(self.fuse(fused))


class AFCNNRegressor(nn.Module):
    def __init__(self, input_dim1: int = 512, input_dim2: int = 4096, fused_dim: int = 1024, *, strided: bool = False):
        super().__init__()
        self.fusion = AttentionFusion(input_dim1, input_dim2, fused_dim)
        self.regressor = CNNRegressor(fused_dim, strided=strided)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.fusion(x1, x2))


class CatCNNRegressor(nn.Module):
    def __init__(self, input_dim1: int = 512, input_dim2: int = 4096, fused_dim: int = 1024, *, strided: bool = False):
        super().__init__()
        self.fusion = ConcatFusion(input_dim1, input_dim2, fused_dim)
        self.regressor = CNNRegressor(fused_dim, strided=strided)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.fusion(x1, x2))


class TBCNNRegressor(nn.Module):
    def __init__(
        self,
        input_dim1: int = 512,
        input_dim2: int = 4096,
        hidden_dim: int = 2048,
        fused_dim: int = 1024,
        *,
        strided: bool = False,
    ):
        super().__init__()
        self.fusion = TwoBranchFusion(input_dim1, input_dim2, hidden_dim, fused_dim)
        self.regressor = CNNRegressor(fused_dim * 2, strided=strided)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.fusion(x1, x2))


class CGCNNRegressor(nn.Module):
    def __init__(self, input_dim1: int = 512, input_dim2: int = 4096, fused_dim: int = 1024, *, strided: bool = False):
        super().__init__()
        self.fusion = CrossGatingFusion(input_dim1, input_dim2, fused_dim)
        self.regressor = CNNRegressor(fused_dim, strided=strided)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.fusion(x1, x2))


class SAFCNNRegressor(nn.Module):
    def __init__(
        self,
        input_dim1: int = 512,
        input_dim2: int = 4096,
        embed_dim: int = 1024,
        num_heads: int = 4,
        *,
        strided: bool = False,
    ):
        super().__init__()
        self.fusion = SelfAttentionFusion(input_dim1, input_dim2, embed_dim, num_heads)
        self.regressor = CNNRegressor(embed_dim, strided=strided)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.fusion(x1, x2))


class CAFCNNRegressor(nn.Module):
    def __init__(
        self,
        input_dim1: int = 512,
        input_dim2: int = 4096,
        fused_dim: int = 1024,
        token_dim: int = 128,
        num_tokens: int = 8,
        num_heads: int = 4,
        dropout: float = 0.1,
        *,
        strided: bool = True,
    ):
        super().__init__()
        self.fusion = CrossAttentionFusion(
            input_dim1=input_dim1,
            input_dim2=input_dim2,
            fused_dim=fused_dim,
            token_dim=token_dim,
            num_tokens=num_tokens,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.regressor = CNNRegressor(fused_dim, strided=strided)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.fusion(x1, x2))


def build_fusion_benchmark(
    method: str,
    *,
    input_dim1: int = 512,
    input_dim2: int = 4096,
    fused_dim: int = 1024,
    hidden_dim: int = 2048,
    token_dim: int = 128,
    num_tokens: int = 8,
    num_heads: int = 4,
    dropout: float = 0.1,
    strided: bool | None = None,
) -> nn.Module:
    method = method.lower()
    if method == "af":
        return AFCNNRegressor(input_dim1, input_dim2, fused_dim, strided=bool(strided))
    if method == "cat":
        return CatCNNRegressor(input_dim1, input_dim2, fused_dim, strided=bool(strided))
    if method == "tb":
        return TBCNNRegressor(input_dim1, input_dim2, hidden_dim, fused_dim, strided=bool(strided))
    if method == "cg":
        return CGCNNRegressor(input_dim1, input_dim2, fused_dim, strided=bool(strided))
    if method == "saf":
        return SAFCNNRegressor(input_dim1, input_dim2, fused_dim, num_heads, strided=bool(strided))
    if method == "caf":
        return CAFCNNRegressor(input_dim1, input_dim2, fused_dim, token_dim, num_tokens, num_heads, dropout, strided=True if strided is None else strided)
    raise ValueError(f"Unsupported fusion benchmark method: {method}")
