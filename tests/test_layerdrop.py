"""LayerDrop semantics: drops vary in train mode, never drop in eval mode.

Catches the most likely regression: someone reverts to the legacy behavior
of dropping POOLED LAYER REPRESENTATIONS at fusion time (which is dropout
on three picked layers, not LayerDrop at all).
"""

from __future__ import annotations

import statistics

import pytest
import torch

from lwff.models import LayerDropTransformer


def test_drop_count_varies_in_train_mode(mock_backbone):
    """In train mode with p>0, the number of dropped layers must vary across forwards."""
    backbone = mock_backbone(d_model=32, num_hidden_layers=12)
    model = LayerDropTransformer(backbone, drop_prob=0.5)
    model.train()
    counts = []
    for _ in range(40):
        _ = model(
            torch.randint(0, 1000, (1, 8)),
            torch.ones(1, 8, dtype=torch.long),
        )
        counts.append(model._dropped_count)
    assert statistics.stdev(counts) > 0.5, (
        f"drop counts should vary across forwards in train mode; got {counts}"
    )
    assert max(counts) <= 12, "cannot drop more layers than exist"


def test_no_drops_in_eval_mode(mock_backbone):
    backbone = mock_backbone(d_model=32, num_hidden_layers=12)
    model = LayerDropTransformer(backbone, drop_prob=0.5)
    model.eval()
    counts = set()
    for _ in range(20):
        _ = model(
            torch.randint(0, 1000, (1, 8)),
            torch.ones(1, 8, dtype=torch.long),
        )
        counts.add(model._dropped_count)
    assert counts == {0}, f"eval mode should never drop; observed counts={counts}"


def test_drop_prob_validation(mock_backbone):
    backbone = mock_backbone(d_model=32, num_hidden_layers=12)
    with pytest.raises(ValueError, match="drop_prob"):
        LayerDropTransformer(backbone, drop_prob=1.0)
    with pytest.raises(ValueError, match="drop_prob"):
        LayerDropTransformer(backbone, drop_prob=-0.1)


def test_diagnostics_include_layers_dropped(mock_backbone):
    backbone = mock_backbone(d_model=32, num_hidden_layers=12)
    model = LayerDropTransformer(backbone, drop_prob=0.5)
    model.train()
    _, diag = model(
        torch.randint(0, 1000, (1, 8)),
        torch.ones(1, 8, dtype=torch.long),
    )
    assert "layers_dropped" in diag
    assert 0 <= diag["layers_dropped"].item() <= 12
