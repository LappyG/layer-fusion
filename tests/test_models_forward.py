"""Every model in MODEL_REGISTRY runs forward+backward with finite outputs.

Catches:
  - Shape mismatches (e.g. someone passed d_boss where d_model belongs)
  - Missing diagnostics keys (downstream eval code crashes without them)
  - Dead parameters (no grad flows after backward)
"""

from __future__ import annotations

import pytest
import torch

from lwff.models import MODEL_REGISTRY


def _kwargs_for(name: str) -> dict:
    """Smaller hyperparameters so the mock backbone fits in seconds."""
    if name in ("tensor_fused", "residual_highway"):
        return {"rank": 4, "d_boss": 32}
    if name == "layer_attention_fusion":
        return {"bottleneck": 8}
    return {}


@pytest.mark.parametrize("model_name", sorted(MODEL_REGISTRY.keys()))
def test_model_forward_and_backward(model_name, mock_backbone, small_batch):
    backbone = mock_backbone(d_model=64, num_hidden_layers=12)
    cls = MODEL_REGISTRY[model_name]
    model = cls(backbone, num_classes=2, **_kwargs_for(model_name))
    model.train()

    logits, diagnostics = model(small_batch["input_ids"], small_batch["attention_mask"])

    assert logits.shape == (2, 2), f"{model_name}: expected (2, 2), got {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), f"{model_name}: non-finite logits"
    assert isinstance(diagnostics, dict), f"{model_name}: diagnostics must be dict"
    assert "h_late" in diagnostics, f"{model_name}: missing h_late in diagnostics"

    loss = logits.sum()
    loss.backward()

    grad_carriers = [
        p for p in model.parameters() if p.requires_grad and p.grad is not None
    ]
    assert grad_carriers, f"{model_name}: no parameters received a grad"
    nonzero_grads = [g for g in grad_carriers if g.grad.abs().sum().item() > 0]
    assert nonzero_grads, f"{model_name}: every grad is exactly zero"


def test_registry_has_all_nine_models():
    expected = {
        "monolithic",
        "linear_concat",
        "weighted_pool",
        "layerdrop",
        "scalearn",
        "scalearn_unfrozen",
        "layer_attention_fusion",
        "tensor_fused",
        "residual_highway",
    }
    assert set(MODEL_REGISTRY.keys()) == expected


def test_residual_highway_exposes_gate_alpha(mock_backbone, small_batch):
    """The novel method MUST expose gate_alpha in diagnostics so the training loop
    can log its trajectory. If this assertion ever breaks, the figures notebook
    loses the gate-α-over-time plot.
    """
    cls = MODEL_REGISTRY["residual_highway"]
    model = cls(mock_backbone(d_model=64, num_hidden_layers=12), rank=4, d_boss=32)
    _, diag = model(small_batch["input_ids"], small_batch["attention_mask"])
    assert "gate_alpha" in diag
    assert diag["gate_alpha"].shape == ()  # scalar tensor
