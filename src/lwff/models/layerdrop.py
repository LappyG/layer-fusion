"""LayerDrop (Fan et al. 2020, ICLR) — faithful implementation.

CRITICAL: differs from the legacy notebook.

  Legacy (`archive/legacy/scripts/build_great_one_notebook.py:411`) dropped three
  ALREADY-POOLED layer representations at fusion time. That is dropout on the
  fusion inputs, not LayerDrop.

  Fan et al. 2020 LayerDrop drops entire transformer ENCODER LAYERS stochastically
  during the backbone forward pass; at evaluation, the full network is used (no
  expectation rescaling needed — the network is trained to be robust to drops).

Implementation: wrap each `backbone.encoder.layer[i].forward` with a stochastic
gate. When dropped, the layer returns `(hidden_states,)` unchanged — a true
identity pass-through inside the encoder stack.

`tests/test_layerdrop.py` asserts the active-layer count varies across forward
passes in train mode and is constant in eval mode.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .base import Diagnostics, FusionModel, masked_mean_pool


class LayerDropTransformer(FusionModel):
    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int = 2,
        drop_prob: float = 0.2,
    ) -> None:
        super().__init__(backbone, num_classes=num_classes)
        if not (0.0 <= drop_prob < 1.0):
            raise ValueError(f"drop_prob must be in [0, 1); got {drop_prob}")
        self.drop_prob = drop_prob
        self.classifier = nn.Linear(self.d_model, num_classes)
        self._dropped_count: int = 0  # last-forward telemetry for tests
        self._install_stochastic_layers()

    def _install_stochastic_layers(self) -> None:
        try:
            encoder_layers = self.backbone.encoder.layer
        except AttributeError as exc:
            raise RuntimeError(
                "LayerDropTransformer expects backbone.encoder.layer (BERT/RoBERTa-style). "
                f"Got backbone type {type(self.backbone).__name__}."
            ) from exc

        model_ref = self  # avoid late-binding closure issues

        def make_wrapped(orig_forward):
            def wrapped(hidden_states: torch.Tensor, *args: Any, **kwargs: Any):
                if model_ref.training and torch.rand((), device=hidden_states.device).item() < model_ref.drop_prob:
                    model_ref._dropped_count += 1
                    # Modern transformers' RobertaLayer.forward returns a torch.Tensor
                    # (not a tuple). Pass-through must match that contract — otherwise
                    # the encoder assigns a tuple to hidden_states and the next layer
                    # crashes on `hidden_states.device`.
                    return hidden_states
                return orig_forward(hidden_states, *args, **kwargs)

            return wrapped

        for layer in encoder_layers:
            layer.forward = make_wrapped(layer.forward)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, Diagnostics]:
        self._dropped_count = 0  # reset per-forward telemetry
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
        pooled = masked_mean_pool(h_late, attention_mask)
        logits = self.classifier(pooled)
        return logits, {
            "h_early": h_early,
            "h_mid": h_mid,
            "h_late": h_late,
            "layers_dropped": torch.tensor(self._dropped_count),
        }
