"""Linear concatenation baseline: concat L/3, 2L/3, L hidden states then linearly project."""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import Diagnostics, FusionModel, masked_mean_pool


class LinearConcatTransformer(FusionModel):
    def __init__(self, backbone: nn.Module, num_classes: int = 2) -> None:
        super().__init__(backbone, num_classes=num_classes)
        self.proj = nn.Linear(3 * self.d_model, self.d_model)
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
        projected = self.proj(torch.cat([h_early, h_mid, h_late], dim=-1))
        pooled = masked_mean_pool(projected, attention_mask)
        logits = self.classifier(pooled)
        return logits, {"h_early": h_early, "h_mid": h_mid, "h_late": h_late}
