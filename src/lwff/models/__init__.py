"""Model registry. All 8 architectures register themselves at import time.

Adding a new model: drop a `<name>.py` here, register the class below, and
add a `configs/model/<name>.yaml` so `experiments/run_train.py` can find it.
"""

from __future__ import annotations

from .adapter_fusion import LayerAttentionFusionTransformer
from .base import Diagnostics, FusionModel, masked_mean_pool
from .cp_triadic import CPTriadicFusion, TensorFusedTransformer
from .layerdrop import LayerDropTransformer
from .linear_concat import LinearConcatTransformer
from .monolithic import MonolithicTransformer
from .residual_highway import ResidualTensorFusedTransformer
from .scalearn import ScaLearnTransformer, ScaLearnUnfrozenTransformer
from .weighted_pool import WeightedLayerPoolingTransformer

# Stable identifiers used by configs and recorded in result JSONs.
MODEL_REGISTRY: dict[str, type[FusionModel]] = {
    "monolithic": MonolithicTransformer,
    "linear_concat": LinearConcatTransformer,
    "weighted_pool": WeightedLayerPoolingTransformer,
    "layerdrop": LayerDropTransformer,
    "scalearn": ScaLearnTransformer,
    "scalearn_unfrozen": ScaLearnUnfrozenTransformer,
    "layer_attention_fusion": LayerAttentionFusionTransformer,
    "tensor_fused": TensorFusedTransformer,
    "residual_highway": ResidualTensorFusedTransformer,
}


def get_model_class(name: str) -> type[FusionModel]:
    if name not in MODEL_REGISTRY:
        known = sorted(MODEL_REGISTRY.keys())
        raise KeyError(f"Unknown model {name!r}. Known: {known}")
    return MODEL_REGISTRY[name]


__all__ = [
    "CPTriadicFusion",
    "Diagnostics",
    "FusionModel",
    "LayerAttentionFusionTransformer",
    "LayerDropTransformer",
    "LinearConcatTransformer",
    "MODEL_REGISTRY",
    "MonolithicTransformer",
    "ResidualTensorFusedTransformer",
    "ScaLearnTransformer",
    "ScaLearnUnfrozenTransformer",
    "TensorFusedTransformer",
    "WeightedLayerPoolingTransformer",
    "get_model_class",
    "masked_mean_pool",
]
