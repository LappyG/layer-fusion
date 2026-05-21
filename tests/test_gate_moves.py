"""The gate-α parameter actually learns.

This is the single most important behavioral test for the novel method: if α
is dead (no grad, or grad never gets applied), the model degenerates to the
linear-highway baseline and the "Parallel Residual Highway" claim is hollow.

The plan calls for 50 steps on 200 real SST-2 examples. We use a mock backbone
+ random labels here to keep the test offline and fast; the contract is "does
the optimizer wire gradient into α" not "does α find a meaningful value on SST-2"
— that is what the actual A100 runs answer.
"""

from __future__ import annotations

import torch

from lwff.models import ResidualTensorFusedTransformer


def test_gate_alpha_moves_and_receives_gradient(mock_backbone):
    torch.manual_seed(42)
    backbone = mock_backbone(d_model=64, num_hidden_layers=12)
    model = ResidualTensorFusedTransformer(
        backbone, rank=4, d_boss=32, gate_init=0.1
    )
    init_alpha = float(model.triadic_gate.item())

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    grad_magnitudes: list[float] = []
    n_steps = 50

    for _ in range(n_steps):
        input_ids = torch.randint(0, 1000, (8, 16))
        attention_mask = torch.ones(8, 16, dtype=torch.long)
        labels = torch.randint(0, 2, (8,))

        optimizer.zero_grad()
        logits, _ = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()

        gate_grad = model.triadic_gate.grad
        assert gate_grad is not None, "gate.grad is None after backward"
        grad_magnitudes.append(float(gate_grad.abs().item()))

        optimizer.step()

    final_alpha = float(model.triadic_gate.item())
    delta = abs(final_alpha - init_alpha)

    assert delta > 0.01, (
        f"gate-α did not move enough in {n_steps} steps: init={init_alpha:.4f}, "
        f"final={final_alpha:.4f}, |Δ|={delta:.6f} ≤ 0.01"
    )
    assert all(g > 0 for g in grad_magnitudes), (
        f"gate-α received zero grad at some step. min grad seen: {min(grad_magnitudes):.3e}"
    )
