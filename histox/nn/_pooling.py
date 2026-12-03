"""Masked pooling layers for bags of tile features."""

from typing import Optional, Tuple

import torch
from torch import nn

from ._aggregator import masked_softmax

__all__ = ['MaskedMeanPool', 'MaskedMaxPool', 'GatedAttentionPool']


def _mask(features: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
    return mask.to(torch.bool)


class MaskedMeanPool(nn.Module):
    """Mean of the real tiles of each bag: ``(B, N, F)`` → ``(B, F)``.

    Bags without real tiles give zeros.
    """

    def forward(self, features: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        w = _mask(features, mask).unsqueeze(-1).to(features.dtype)
        return (features * w).sum(1) / w.sum(1).clamp(min=1)


class MaskedMaxPool(nn.Module):
    """Element-wise maximum over the real tiles of each bag: ``(B, N, F)`` → ``(B, F)``.

    Bags without real tiles give zeros.
    """

    def forward(self, features: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = _mask(features, mask).unsqueeze(-1)
        out = features.masked_fill(~m, float('-inf')).amax(1)
        return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


class GatedAttentionPool(nn.Module):
    """Gated attention pooling (Ilse et al., ICML 2018).

    Scores each tile with ``w^T (tanh(V h) * sigmoid(U h))``, normalizes the
    scores over the real tiles of each bag, and returns the weighted sum.

    Args:
        in_features (int): Tile feature dimension ``F``.
        hidden (int): Attention hidden dimension. Defaults to 128.
        dropout (float): Dropout on the hidden activations. Defaults to 0.

    Returns from ``forward(features, mask)``: ``(pooled (B, F), weights (B, N))``.
    """

    def __init__(self, in_features: int, hidden: int = 128, dropout: float = 0.0) -> None:
        super().__init__()
        self.attention_v = nn.Sequential(nn.Linear(in_features, hidden), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(in_features, hidden), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)
        self.attention_w = nn.Linear(hidden, 1)

    def forward(
        self, features: torch.Tensor, mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.dropout(self.attention_v(features) * self.attention_u(features))
        weights = masked_softmax(self.attention_w(h).squeeze(-1), mask, dim=1)
        return (weights.unsqueeze(-1) * features).sum(1), weights
