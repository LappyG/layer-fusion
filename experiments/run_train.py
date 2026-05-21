"""Phase 1 stub. Phase 2 will implement real training.

This script's contract (final, used by configs/, aggregate.py, and the test suite):

    python experiments/run_train.py \
        --model residual_highway \
        --dataset sst2 \
        --backbone roberta-base \
        --seed 0 \
        [--smoke]

Writes one JSON per run to results/<git_sha>/<config_hash>/run.json containing:
  - resolved config (model, dataset, backbone, seed, hp grid pick, ...)
  - git_sha, wall_clock_seconds, started_at_iso8601 (REQUIRED by aggregate.py)
  - per-epoch train/dev loss, accuracy, f1
  - gate_alpha trajectory (if model exposes one)
  - per-parameter-group grad norms
  - dev predictions saved alongside for paired bootstrap

aggregate.py REJECTS any JSON missing git_sha, config_hash, or wall_clock.
This is the primary regression guard against ever shipping fake results again.
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one (model, dataset, seed) cell.")
    parser.add_argument("--model", required=False, help="Model name from MODEL_REGISTRY")
    parser.add_argument("--dataset", required=False, help="GLUE split: sst2|mrpc|qnli|rte|mnli")
    parser.add_argument("--backbone", default="roberta-base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="1 epoch on 100 examples; CPU OK")
    args = parser.parse_args(argv)

    from lwff.models import MODEL_REGISTRY

    if not MODEL_REGISTRY:
        print(
            "ERROR: MODEL_REGISTRY is empty. Phase 1 skeleton only — Phase 2 must populate "
            "src/lwff/models/ before `make smoke` or any training can run.",
            file=sys.stderr,
        )
        return 2

    # Real implementation lands in Phase 2.
    raise NotImplementedError("Phase 2: implement training loop wiring through src/lwff/train/loop.py")


if __name__ == "__main__":
    sys.exit(main())
