"""Deterministic seeding used by every training run.

Sets the standard Python/NumPy/PyTorch RNG state, plus the deterministic
cuDNN flags so a (model, dataset, seed) cell is reproducible across machines
(assuming same library versions).
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, *, deterministic: bool = True) -> None:
    """Set Python, NumPy, PyTorch CPU & CUDA seeds; toggle cuDNN determinism.

    Pass `deterministic=False` to allow cuDNN to pick algorithm heuristics — only
    useful if you need throughput more than reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
