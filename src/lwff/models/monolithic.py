"""Monolithic baseline: classify from the mean-pooled final encoder layer only.

This is the standard fine-tuning recipe (no layer fusion). All other
architectures should beat this if multi-layer fusion is worth its parameters.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import Diagnostics, FusionModel, masked_mean_pool


class MonolithicTransformer(FusionModel):
    def __init__(self, backbone: nn.Module, num_classes: int = 2) -> None:
        super().__init__(backbone, num_classes=num_classes)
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
        h_late = outputs.hidden_states[self.num_hidden_layers]
        pooled = masked_mean_pool(h_late, attention_mask)
        logits = self.classifier(pooled)
        return logits, {"h_late": h_late}
