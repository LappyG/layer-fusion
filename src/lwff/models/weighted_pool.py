"""Weighted layer pooling baseline.

Softmax-weighted convex combination of three picked hidden states. Mirrors the
ELMo-style weighted pooling (Peters et al. 2018) restricted to three layers.
The full ELMo recipe weights all layers; we restrict to L/3, 2L/3, L for an
apples-to-apples comparison with the other 3-layer fusion baselines.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Diagnostics, FusionModel, masked_mean_pool


class WeightedLayerPoolingTransformer(FusionModel):
    def __init__(self, backbone: nn.Module, num_classes: int = 2) -> None:
        super().__init__(backbone, num_classes=num_classes)
        self.weights = nn.Parameter(torch.ones(3))
        self.classifier = nn.Linear(self.d_model, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, Diagnostics]:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        e, m, l = self.picked_layer_indices()
        h_early, h_mid, h_late = (
            outputs.hidden_states[e],
            outputs.hidden_states[m],
            outputs.hidden_states[l],
        )
        w = F.softmax(self.weights, dim=0)
        fused = w[0] * h_early + w[1] * h_mid + w[2] * h_late
        pooled = masked_mean_pool(fused, attention_mask)
        logits = self.classifier(pooled)
        return logits, {
            "h_early": h_early,
            "h_mid": h_mid,
            "h_late": h_late,
            "layer_weights": w.detach(),
        }
