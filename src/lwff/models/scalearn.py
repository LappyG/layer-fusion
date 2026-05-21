"""ScaLearn (Tian et al. 2024) — single-task simplified variant.

Tian et al. propose learning per-layer scalar coefficients on top of a frozen
backbone, originally for multi-task transfer. For our single-task GLUE setting
we restrict to one task and learn one scalar per layer per task:

    z = sum_{i=0..L} α_i · H_i             (i indexes embeddings + L encoder layers)
    logits = classifier(MaskedMeanPool(z))

The backbone is frozen so the only trainable parameters (apart from the
classifier) are the L+1 layer coefficients.

CRITICAL: this differs from the legacy notebook's ScaLearnTransformer, which
used a small MLP router conditioned on the late-layer pool to produce three
weights for the L/3, 2L/3, L hidden states. That is a soft routing baseline,
not ScaLearn. We rename our trained-from-scratch variant honestly here and
include a citation in the docstring.

Reference: Tian et al. 2024, "ScaLearn: Simple and Highly Parameter-Efficient
Task Transfer by Learning to Scale" (TMLR).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import Diagnostics, FusionModel, masked_mean_pool


class ScaLearnTransformer(FusionModel):
    """Faithful ScaLearn: frozen backbone, only L+1 scalar coefficients + classifier train."""

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int = 2,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__(backbone, num_classes=num_classes)
        n_states = self.num_hidden_layers + 1  # embeddings + L encoder layers
        self.layer_coefficients = nn.Parameter(torch.full((n_states,), 1.0 / n_states))
        self.classifier = nn.Linear(self.d_model, num_classes)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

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
        all_hidden = outputs.hidden_states  # tuple length L+1, each (B, N, D)

        stacked = torch.stack(list(all_hidden), dim=0)  # (L+1, B, N, D)
        weighted = (self.layer_coefficients.view(-1, 1, 1, 1) * stacked).sum(dim=0)
        pooled = masked_mean_pool(weighted, attention_mask)
        logits = self.classifier(pooled)

        e, m, l = self.picked_layer_indices()
        return logits, {
            "h_early": all_hidden[e],
            "h_mid": all_hidden[m],
            "h_late": all_hidden[l],
            "layer_coefficients": self.layer_coefficients.detach(),
        }


class ScaLearnUnfrozenTransformer(ScaLearnTransformer):
    """ScaLearn with the backbone left trainable.

    Not the original Tian 2024 setup — we include this as a parity baseline so the
    table can disentangle "ScaLearn's gain comes from layer coefficients" from
    "ScaLearn's gain is lost compared to full fine-tuning". Same architecture,
    same diagnostics, only `freeze_backbone=False`.
    """

    def __init__(self, backbone: nn.Module, num_classes: int = 2) -> None:
        super().__init__(backbone, num_classes=num_classes, freeze_backbone=False)
