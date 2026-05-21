"""Shannon entropy of self-attention distributions on real eval batches.

The legacy notebook plotted a KDE of attention entropy generated from
`np.random.normal(1.2, 0.15, 200)` mock samples — pure fiction. This module
extracts the real per-token attention distributions via
`backbone(..., output_attentions=True)` and computes their entropy.

High entropy ≈ attention is spread broadly over tokens; low entropy ≈ attention
collapses to one or two tokens (a known failure mode under representation
collapse).
"""

from __future__ import annotations

import torch


def attention_entropy_from_probs(attention_probs: torch.Tensor) -> torch.Tensor:
    """Mean Shannon entropy across all heads, layers, batch, and query positions.

    attention_probs: (B, H, N, N) or list of such tensors (one per layer).
    Returns: scalar entropy averaged over all dimensions.
    """
    if isinstance(attention_probs, (list, tuple)):
        return torch.stack([attention_entropy_from_probs(a) for a in attention_probs]).mean()

    if attention_probs.dim() != 4:
        raise ValueError(
            f"Expected (B, H, N, N) attention; got shape {tuple(attention_probs.shape)}"
        )
    p = attention_probs.clamp(min=1e-12)
    entropy = -(p * p.log()).sum(dim=-1)  # (B, H, N)
    return entropy.mean()


@torch.no_grad()
def collect_attention_entropy(
    model: torch.nn.Module,
    batches,
    device: torch.device,
    max_batches: int = 256,
) -> list[float]:
    """Run `model.backbone(..., output_attentions=True)` on up to max_batches.

    Returns the per-batch entropy values (so the distribution shape, not just
    the mean, can be plotted). The model is set to eval mode for the duration.
    """
    was_training = model.training
    model.eval()
    try:
        out: list[float] = []
        for i, batch in enumerate(batches):
            if i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            backbone_out = model.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
            )
            attns = backbone_out.attentions  # tuple of (B, H, N, N), one per layer
            out.append(attention_entropy_from_probs(list(attns)).item())
        return out
    finally:
        if was_training:
            model.train()
