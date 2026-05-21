"""Shared pytest fixtures: mock RoBERTa-style backbone, small batches.

The mock backbone mimics the structure that every FusionModel touches:
  - .config.hidden_size, .config.num_hidden_layers
  - .encoder.layer (ModuleList) — needed by LayerDropTransformer
  - .forward(input_ids, attention_mask, output_hidden_states=, output_attentions=)
    returning an object with .hidden_states and (optionally) .attentions

Using a mock keeps the test suite fast, offline, and decoupled from HF downloads.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Make `import lwff` work when tests are run as `pytest tests/` from the repo root
# without first `pip install -e .` (useful in CI / smoke environments).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


class _MockLayer(nn.Module):
    """Matches modern transformers RobertaLayer: forward returns a torch.Tensor.

    The older HF API returned a tuple `(hidden_states,)`; modern (4.40+) returns
    just the tensor. Keeping the mock in lock-step with the real API ensures
    LayerDrop's wrap-and-pass-through logic is tested against the right contract.
    """

    def __init__(self, d: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, hidden_states, *args, **kwargs):
        return self.lin(hidden_states)


class _MockBackbone(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        num_hidden_layers: int = 12,
        vocab_size: int = 1000,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)

        class _Cfg:
            pass

        self.config = _Cfg()
        self.config.hidden_size = d_model
        self.config.num_hidden_layers = num_hidden_layers
        self.config.vocab_size = vocab_size
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(
            [_MockLayer(d_model) for _ in range(num_hidden_layers)]
        )

    def forward(
        self,
        input_ids,
        attention_mask=None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
    ):
        h = self.embed(input_ids)
        hidden_states = [h]
        attentions = []
        for layer in self.encoder.layer:
            h = layer.forward(h, attention_mask)
            hidden_states.append(h)
            if output_attentions:
                B, N = input_ids.size(0), input_ids.size(1)
                # 4 mock attention heads
                attns = torch.softmax(torch.randn(B, 4, N, N), dim=-1)
                attentions.append(attns)

        class _Out:
            pass

        out = _Out()
        out.hidden_states = tuple(hidden_states)
        if output_attentions:
            out.attentions = tuple(attentions)
        return out


@pytest.fixture
def mock_backbone():
    """Return the mock backbone CLASS — call with kwargs to instantiate."""
    return _MockBackbone


@pytest.fixture
def small_batch():
    """Tiny (B=2, N=8) classification batch with seeded determinism."""
    torch.manual_seed(0)
    return {
        "input_ids": torch.randint(0, 1000, (2, 8)),
        "attention_mask": torch.ones(2, 8, dtype=torch.long),
        "labels": torch.randint(0, 2, (2,)),
    }
