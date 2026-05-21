"""Model registry. Phase 2 will populate this.

Every concrete model module registers itself by adding an entry to
MODEL_REGISTRY at import time. experiments/run_train.py looks up models
by string name from configs, so adding a new model means:
  1. Create src/lwff/models/<name>.py with a class that subclasses FusionModel
  2. Add a line `MODEL_REGISTRY["<name>"] = MyClass` to this file
  3. Add configs/model/<name>.yaml
"""

from __future__ import annotations

from .base import Diagnostics, FusionModel

# Populated in Phase 2. Keys are stable identifiers used by configs and result JSONs.
MODEL_REGISTRY: dict[str, type[FusionModel]] = {}


def get_model_class(name: str) -> type[FusionModel]:
    if name not in MODEL_REGISTRY:
        known = sorted(MODEL_REGISTRY.keys())
        raise KeyError(f"Unknown model {name!r}. Known: {known}")
    return MODEL_REGISTRY[name]


__all__ = ["Diagnostics", "FusionModel", "MODEL_REGISTRY", "get_model_class"]
