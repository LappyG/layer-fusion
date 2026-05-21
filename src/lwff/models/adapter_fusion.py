"""LayerAttentionFusion — attention over three per-layer bottleneck adapters.

HONEST NAMING. The legacy notebook called this `AdapterFusionTransformer` and
attributed it to Pfeiffer et al. 2021 ("AdapterFusion: Non-Destructive Task
Composition"). That paper composes adapters pretrained on DIFFERENT TASKS into
a fusion module. This file composes three bottleneck adapters trained jointly
on the SAME TASK, one per picked layer (L/3, 2L/3, L), with a single-head
attention mechanism keyed on the late-layer representation.

So this is *not* AdapterFusion. It is one of our own baselines and is named
`LayerAttentionFusion` to reflect what it actually does.

Per-layer bottleneck:    a_i = h_i + Bottleneck_i(h_i)
Attention over layers:   q = W_q · a_late ; k_i = W_k · a_i
                         fused = sum_i softmax_i(q·k_i / sqrt(D)) · a_i
Classifier:              logits = W_cls · MaskedMeanPool(fused)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Diagnostics, FusionModel, masked_mean_pool


class LayerAttentionFusionTransformer(FusionModel):
    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int = 2,
        bottleneck: int = 64,
    ) -> None:
        super().__init__(backbone, num_classes=num_classes)
        d = self.d_model

        def make_adapter() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(d, bottleneck),
                nn.GELU(),
                nn.Linear(bottleneck, d),
            )

        self.adapter_early = make_adapter()
        self.adapter_mid = make_adapter()
        self.adapter_late = make_adapter()
        self.query_proj = nn.Linear(d, d)
        self.key_proj = nn.Linear(d, d)
        self.classifier = nn.Linear(d, num_classes)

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

        a_early = h_early + self.adapter_early(h_early)
        a_mid = h_mid + self.adapter_mid(h_mid)
        a_late = h_late + self.adapter_late(h_late)

        query = self.query_proj(a_late)  # (B, N, D)
        keys = torch.stack(
            [self.key_proj(a_early), self.key_proj(a_mid), self.key_proj(a_late)],
            dim=2,
        )  # (B, N, 3, D)

        scores = torch.einsum("bnd,bnkd->bnk", query, keys) / math.sqrt(query.size(-1))
        attn = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, N, 3, 1)
        fused = (
            attn[:, :, 0] * a_early + attn[:, :, 1] * a_mid + attn[:, :, 2] * a_late
        )

        pooled = masked_mean_pool(fused, attention_mask)
        logits = self.classifier(pooled)
        return logits, {"h_early": h_early, "h_mid": h_mid, "h_late": h_late}
