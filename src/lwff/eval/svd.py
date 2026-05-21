"""SVD spectrum extraction for trained weight tensors.

Used post-training to inspect the rank of the CP factor weights W_early,
W_mid, W_late and the linear-highway projection. The legacy notebook's SVD
decay plot was generated from `torch.randn()` mocks — this module reads from
real trained checkpoints.
"""

from __future__ import annotations

import torch


def singular_values(weight: torch.Tensor, flatten_to_2d: bool = True) -> torch.Tensor:
    """Singular values of a weight tensor, sorted descending.

    For CP factors with shape (rank, d_boss, d_model) the conventional choice
    is to look at the unfolding (rank, d_boss * d_model) — flatten_to_2d does
    this automatically for >2D tensors.
    """
    W = weight.detach().to(torch.float32)
    if W.dim() > 2 and flatten_to_2d:
        W = W.reshape(W.size(0), -1)
    if W.dim() != 2:
        raise ValueError(f"Expected 2D tensor (or higher with flatten_to_2d); got shape {tuple(W.shape)}")
    return torch.linalg.svdvals(W)


def normalized_spectrum(weight: torch.Tensor) -> torch.Tensor:
    """Singular values normalized by the largest (s[0] = 1)."""
    s = singular_values(weight)
    s = s / s[0].clamp(min=1e-12)
    return s


def effective_rank(weight: torch.Tensor, threshold: float = 1e-3) -> int:
    """Count of singular values above a fraction `threshold` of s[0]."""
    s = normalized_spectrum(weight)
    return int((s > threshold).sum().item())
