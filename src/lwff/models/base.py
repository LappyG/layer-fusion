"""Base class for all fusion models in this study.

Every concrete model (Monolithic, LinearConcat, WeightedPool, LayerDrop, ScaLearn,
LayerAttentionFusion, TensorFused, ResidualHighway) inherits from FusionModel and
returns the same shape: (logits, diagnostics_dict). The diagnostics dict carries
the hidden states picked for fusion (`h_early`, `h_mid`, `h_late`) plus any
model-specific scalars (e.g. `gate_alpha` for ResidualHighway). Downstream code
in src/lwff/eval/ pulls from this dict — no model-specific branching anywhere
else in the codebase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


Diagnostics = dict[str, torch.Tensor]


def masked_mean_pool(x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Token-mean-pool over the sequence dim using a binary attention mask.

    x: (B, N, D) hidden states.
    attention_mask: (B, N) with 1 for valid tokens, 0 for padding.
    Returns: (B, D) mean over non-padding positions.

    Padding-aware mean is used everywhere instead of CLS pooling so RoBERTa's
    (non-trained) <s> head does not dominate; matches the legacy notebook.
    """
    mask = attention_mask.unsqueeze(-1).to(x.dtype).expand_as(x)
    summed = (x * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


class FusionModel(nn.Module, ABC):
    """Abstract base for layer-fusion classifiers built on a HF transformer backbone.

    Concrete subclasses must implement `forward` and may override `picked_layer_indices`
    to choose which hidden states to fuse. The default picks early=L/3, mid=2L/3, late=L
    where L = `backbone.config.num_hidden_layers`. This matches the legacy code's
    L4/L8/L12 split for RoBERTa-base (L=12) and generalizes to RoBERTa-large (L=24).
    """

    def __init__(self, backbone: nn.Module, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes

    @property
    def d_model(self) -> int:
        return int(self.backbone.config.hidden_size)

    @property
    def num_hidden_layers(self) -> int:
        return int(self.backbone.config.num_hidden_layers)

    def picked_layer_indices(self) -> tuple[int, int, int]:
        L = self.num_hidden_layers
        return (L // 3, 2 * (L // 3), L)

    @abstractmethod
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, Diagnostics]:
        """Return (logits[B, num_classes], diagnostics dict).

        The diagnostics dict must contain `h_late` (always available since
        every model uses at least the final layer). Multi-layer fusion models
        additionally populate `h_early` and `h_mid`. Model-specific scalars
        (e.g. `gate_alpha`) go in the same dict.
        """
        raise NotImplementedError
