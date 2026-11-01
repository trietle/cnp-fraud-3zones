"""Ablation-friendly network with independent attention and residual switches.

Block definition (width W, depth D blocks):
    f = Dropout(ReLU(BatchNorm(Linear(x))))         always present
    f = Attn(LayerNorm(f))                          only if attention=True
    out = x + f                                     only if residual=True, else out = f
So the four variants differ only by those two switches. The residual skip wraps the whole
block, which keeps "attention only" free of any skip path.
Attention runs across n_tokens tokens made by reshaping the width into (n_tokens, W/n_tokens).
"""

from __future__ import annotations

import torch
from torch import nn


class TokenAttention(nn.Module):
    def __init__(self, width: int, n_tokens: int, heads: int, dropout: float):
        super().__init__()
        if width % n_tokens:
            raise ValueError(f"width {width} must be divisible by n_tokens {n_tokens}")
        self.n_tokens, self.dim = n_tokens, width // n_tokens
        if self.dim % heads:
            raise ValueError(f"token dim {self.dim} must be divisible by heads {heads}")
        self.norm = nn.LayerNorm(self.dim)
        self.attn = nn.MultiheadAttention(self.dim, heads, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        t = self.norm(x.view(b, self.n_tokens, self.dim))
        out, _ = self.attn(t, t, t, need_weights=False)
        return out.reshape(b, -1)


class Block(nn.Module):
    def __init__(self, width, dropout, attention, residual, n_tokens, heads):
        super().__init__()
        self.ff = nn.Sequential(nn.Linear(width, width), nn.BatchNorm1d(width), nn.ReLU(),
                                nn.Dropout(dropout))
        self.attn = TokenAttention(width, n_tokens, heads, dropout) if attention else None
        self.residual = residual

    def forward(self, x):
        f = self.ff(x)
        if self.attn is not None:
            f = self.attn(f)
        return x + f if self.residual else f


class BlockNet(nn.Module):
    def __init__(self, in_dim: int, width: int = 128, depth: int = 3, dropout: float = 0.1,
                 attention: bool = False, residual: bool = False, n_tokens: int = 8,
                 heads: int = 4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, width), nn.BatchNorm1d(width), nn.ReLU())
        self.blocks = nn.Sequential(*[
            Block(width, dropout, attention, residual, n_tokens, heads) for _ in range(depth)])
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        return self.head(self.blocks(self.inp(x))).squeeze(-1)
