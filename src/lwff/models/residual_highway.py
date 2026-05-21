"""Parallel Residual Highway Tensor Fusion — the proposed novel architecture.

Two streams combined residually:

  Z = LayerNorm(Linear([H_early; H_mid; H_late])) + α · S

where S is the CP triadic stream (`cp_triadic.CPTriadicFusion`) and α is a
learnable scalar gate initialized at 0.1. The linear stream guarantees a
gradient pathway to H_early/H_mid that does not depend on the alignment of
the other layers — the empirical hypothesis is that this prevents the
representational collapse measured in `TensorFusedTransformer`.

The diagnostics dict exposes `gate_alpha` so the training loop can log its
trajectory; the test suite checks that α actually moves during training
(see `tests/test_gate_moves.py`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import Diagnostics, FusionModel, masked_mean_pool
from .cp_triadic import CPTriadicFusion


class ResidualTensorFusedTransformer(FusionModel):
    def __init__(
        self,
        backbone: nn.Module,
        rank: int = 32,
        d_boss: int = 512,
        num_classes: int = 2,
        gate_init: float = 0.1,
    ) -> None:
        super().__init__(backbone, num_classes=num_classes)
        self.fusion = CPTriadicFusion(rank=rank, d_boss=d_boss, d_model=self.d_model)
        self.linear_highway = nn.Linear(3 * self.d_model, d_boss)
        self.highway_norm = nn.LayerNorm(d_boss)
        self.triadic_gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.classifier = nn.Linear(d_boss, num_classes)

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

        linear_stream = self.highway_norm(
            self.linear_highway(torch.cat([h_early, h_mid, h_late], dim=-1))
        )
        _, triadic_stream = self.fusion(h_early, h_mid, h_late, attention_mask)

        fused = linear_stream + self.triadic_gate * triadic_stream
        pooled = masked_mean_pool(fused, attention_mask)
        logits = self.classifier(pooled)

        return logits, {
            "h_early": h_early,
            "h_mid": h_mid,
            "h_late": h_late,
            "gate_alpha": self.triadic_gate.detach(),
        }
