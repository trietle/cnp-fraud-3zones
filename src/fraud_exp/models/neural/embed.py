"""Embedding front end for categorical code columns and optional PLR numeric embeddings.

Input rows are float32 with the layout [codes (n_cat) | numerics (n_num) | indicators (n_ind)].
Codes are integers with 0 = unknown or rare. They are cast to long and looked up. Numerics are
used as they are, or with PLR embeddings (Gorishniy et al. 2022, arXiv 2203.05556): per feature,
periodic features sin/cos(2 pi c x) with learned frequencies c, then a per feature Linear and ReLU.
The parts are concatenated and passed to a body network that returns logits of shape (batch,).
"""

from __future__ import annotations

import math

import torch
from torch import nn


def embedding_dim(cardinality: int, max_dim: int = 32) -> int:
    return int(min(max_dim, max(2, round(1.6 * cardinality ** 0.56))))


class LinearHead(nn.Module):
    """Logistic regression body: a single linear layer."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)


class PLREmbedding(nn.Module):
    """Periodic, Linear, ReLU embedding of every numeric feature. (B, n) -> (B, n * d)."""

    def __init__(self, n_features: int, k: int = 16, d: int = 8, sigma: float = 0.1):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_features, k) * sigma)
        bound = 1 / math.sqrt(2 * k)
        self.weight = nn.Parameter(torch.empty(n_features, 2 * k, d).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(n_features, d))
        self.out_dim = n_features * d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = 2 * math.pi * self.freq[None] * x[..., None]            # (B, n, k)
        f = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)          # (B, n, 2k)
        out = torch.relu(torch.einsum("bnk,nkd->bnd", f, self.weight) + self.bias)
        return out.reshape(x.shape[0], -1)


class EmbedNet(nn.Module):
    def __init__(self, cardinalities: list[int], n_num: int, make_body, max_dim: int = 32,
                 n_ind: int = 0, plr: dict | None = None):
        super().__init__()
        self.n_cat, self.n_num, self.n_ind = len(cardinalities), n_num, n_ind
        dims = [embedding_dim(c, max_dim) for c in cardinalities]
        self.embs = nn.ModuleList(
            [nn.Embedding(c, d) for c, d in zip(cardinalities, dims, strict=True)])
        self.plr = PLREmbedding(n_num, **plr) if plr and n_num else None
        num_dim = self.plr.out_dim if self.plr is not None else n_num
        self.body = make_body(sum(dims) + num_dim + n_ind)

    def front(self, x: torch.Tensor) -> torch.Tensor:
        """Embedded vector that feeds the body. Attributions are computed on this vector."""
        a, b = self.n_cat, self.n_cat + self.n_num
        parts = [e(x[:, i].long()) for i, e in enumerate(self.embs)]
        num = x[:, a:b]
        parts.append(self.plr(num) if self.plr is not None else num)
        parts.append(x[:, b:b + self.n_ind])
        return torch.cat(parts, dim=1)

    def span_index(self) -> list[int]:
        """For every column of front(x), the index of the input feature it came from.
        Input feature order is [codes | numerics | indicators]."""
        ids: list[int] = []
        for i, e in enumerate(self.embs):
            ids += [i] * e.embedding_dim
        per = self.plr.out_dim // self.n_num if self.plr is not None else 1
        for j in range(self.n_num):
            ids += [self.n_cat + j] * per
        ids += [self.n_cat + self.n_num + k for k in range(self.n_ind)]
        return ids

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(self.front(x))
