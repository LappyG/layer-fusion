"""CP Triadic Tensor Fusion (Pure variant — exhibits representational collapse).

Three layer factors W_early, W_mid, W_late ∈ ℝ^(R × d_boss × d_model) project
each layer's hidden state, the projections are spherically normalized, and
their elementwise product is summed over the rank dimension (canonical-polyadic
form). The summed tensor is LayerNorm'd to produce the fused token features.

The legacy notebook conjectured (`archive/legacy/scripts/build_great_one_notebook.py:69`)
that this pure variant suffers from representational collapse — that conjecture
is what the rest of this project measures empirically. The ResidualHighway
variant (`residual_highway.py`) is the proposed fix.

References:
- Kolda & Bader 2009, "Tensor Decompositions and Applications" (CP/CANDECOMP/PARAFAC)
- Zadeh et al. 2017, "Tensor Fusion Network" (multiplicative multimodal fusion)
- Liu et al. 2018, "Efficient Low-rank Multimodal Fusion" (low-rank CP factorization)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Diagnostics, FusionModel, masked_mean_pool


class CPTriadicFusion(nn.Module):
    """Low-rank canonical-polyadic triadic fusion layer.

    Inputs: three (B, N, d_model) hidden states + an attention mask.
    Returns: (pooled (B, d_boss), per-token (B, N, d_boss)) — the second
    output is what gets gated into the linear stream in ResidualHighway.
    """

    def __init__(self, rank: int = 32, d_boss: int = 512, d_model: int = 768) -> None:
        super().__init__()
        self.rank = rank
        self.d_boss = d_boss
        self.d_model = d_model

        self.W_early = nn.Parameter(torch.empty(rank, d_boss, d_model))
        self.W_mid = nn.Parameter(torch.empty(rank, d_boss, d_model))
        self.W_late = nn.Parameter(torch.empty(rank, d_boss, d_model))
        self.reset_parameters()
        self.layer_norm = nn.LayerNorm(d_boss)

    def reset_parameters(self) -> None:
        std = 1.0 / math.sqrt(self.d_model)
        nn.init.normal_(self.W_early, std=std)
        nn.init.normal_(self.W_mid, std=std)
        nn.init.normal_(self.W_late, std=std)

    def forward(
        self,
        h_early: torch.Tensor,
        h_mid: torch.Tensor,
        h_late: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a = torch.einsum("bnd,rkd->brnk", h_early, self.W_early)
        b = torch.einsum("bnd,rkd->brnk", h_mid, self.W_mid)
        c = torch.einsum("bnd,rkd->brnk", h_late, self.W_late)

        hat_a = F.normalize(a, dim=-1) * math.sqrt(self.d_boss)
        hat_b = F.normalize(b, dim=-1) * math.sqrt(self.d_boss)
        hat_c = F.normalize(c, dim=-1) * math.sqrt(self.d_boss)

        s = torch.sum(hat_a * hat_b * hat_c, dim=1) / math.sqrt(self.rank)
        norm_s = self.layer_norm(s)
        pooled = masked_mean_pool(norm_s, attention_mask)
        return pooled, norm_s


class TensorFusedTransformer(FusionModel):
    """Pure CP triadic fusion classifier — the 'collapse-prone' control condition."""

    def __init__(
        self,
        backbone: nn.Module,
        rank: int = 32,
        d_boss: int = 512,
        num_classes: int = 2,
    ) -> None:
        super().__init__(backbone, num_classes=num_classes)
        self.fusion = CPTriadicFusion(rank=rank, d_boss=d_boss, d_model=self.d_model)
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
        pooled, _ = self.fusion(h_early, h_mid, h_late, attention_mask)
        logits = self.classifier(pooled)
        return logits, {"h_early": h_early, "h_mid": h_mid, "h_late": h_late}
