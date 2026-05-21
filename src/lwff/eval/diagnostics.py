"""High-fidelity gradient & activation flow verification.

Ported from `archive/legacy/scripts/ablation_study.py:572-661`. That function was
already correct — it uses real autograd, not mocking — and is salvaged here. The
purpose is to verify on a trained or initialized `ResidualTensorFusedTransformer`
that:

  1. Both the linear-highway stream and the gated-triadic stream carry non-trivial
     activations (mean-absolute energy).
  2. Both streams backpropagate non-trivial gradients (L2 norm).
  3. The gated triadic contribution is within an expected ratio band of the linear
     stream (per the architecture's design: the linear stream is the convex anchor,
     the triadic stream is a small perturbation).

Returns a structured dict so the training loop / aggregate script can log values
without parsing prints.
"""

from __future__ import annotations

from typing import Iterable

import torch

from ..models.residual_highway import ResidualTensorFusedTransformer


@torch.enable_grad()
def verify_gradient_and_activation_flow(
    model: ResidualTensorFusedTransformer,
    batches: Iterable,
    device: torch.device,
) -> dict[str, float]:
    """Run a forward + manual-autograd pass; return activation & sensitivity stats.

    `batches` should yield at least one batch with `input_ids` and `attention_mask`.
    The model is forced to eval mode for the duration (parameters still receive
    gradients via `requires_grad_(True)` on the detached hidden states).
    """
    model.to(device).eval()
    batch = next(iter(batches))
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    # Backbone forward (no_grad) — we then detach hidden states and require grads
    # on them, so the autograd graph starts at the fusion module, not the backbone.
    with torch.no_grad():
        backbone_out = model.backbone(
            input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True
        )
    e, m, l = model.picked_layer_indices()
    h_early = backbone_out.hidden_states[e].detach().requires_grad_(True)
    h_mid = backbone_out.hidden_states[m].detach().requires_grad_(True)
    h_late = backbone_out.hidden_states[l].detach().requires_grad_(True)

    concat_h = torch.cat([h_early, h_mid, h_late], dim=-1)
    linear_stream = model.highway_norm(model.linear_highway(concat_h))
    _, triadic_stream = model.fusion(h_early, h_mid, h_late, attention_mask)
    gated_triadic = model.triadic_gate * triadic_stream
    fused = linear_stream + gated_triadic

    # Manual masked-mean pool + classifier (same logic as forward)
    mask = attention_mask.unsqueeze(-1).to(fused.dtype).expand_as(fused)
    pooled = (fused * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    logits = model.classifier(pooled)

    mae_linear = linear_stream.abs().mean().item()
    mae_raw_triadic = triadic_stream.abs().mean().item()
    mae_gated_triadic = gated_triadic.abs().mean().item()
    gate_alpha = model.triadic_gate.item()

    # Jacobian sensitivity — gradient norms of a mock scalar wrt the two streams
    loss_mock = logits.abs().sum()
    grad_linear = torch.autograd.grad(loss_mock, linear_stream, retain_graph=True)[0]
    grad_triadic = torch.autograd.grad(loss_mock, triadic_stream, retain_graph=False)[0]
    sens_linear = grad_linear.norm(p=2).item()
    sens_triadic = grad_triadic.norm(p=2).item()

    activation_ratio_pct = 100.0 * mae_gated_triadic / max(mae_linear, 1e-12)
    sensitivity_ratio_pct = 100.0 * sens_triadic / max(sens_linear, 1e-12)

    return {
        "gate_alpha": gate_alpha,
        "mae_linear_stream": mae_linear,
        "mae_raw_triadic_stream": mae_raw_triadic,
        "mae_gated_triadic_stream": mae_gated_triadic,
        "grad_l2_linear_stream": sens_linear,
        "grad_l2_triadic_stream": sens_triadic,
        "activation_ratio_pct": activation_ratio_pct,
        "sensitivity_ratio_pct": sensitivity_ratio_pct,
    }
