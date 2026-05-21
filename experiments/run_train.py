"""Train one (model, dataset, seed, backbone) cell and write the result JSON.

Contract (final — used by configs, aggregate.py, the test suite):

    python experiments/run_train.py \\
        --model residual_highway \\
        --dataset sst2 \\
        --backbone roberta-base \\
        --seed 0 \\
        [--lr 2e-5 --batch-size 32 --max-epochs 10] \\
        [--smoke]

Writes results/<git_sha>/<config_hash>/run.json containing:
  - resolved config (model, dataset, backbone, seed, lr, batch_size, ...)
  - git_sha, wall_clock_seconds, started_at_iso8601 (REQUIRED by aggregate.py)
  - per-epoch train/dev loss, dev metrics, gate_alpha (if applicable), grad_norm_total
  - best_dev_metrics and best_epoch
  - dev_predictions + dev_labels for paired bootstrap

aggregate.py REJECTS any JSON missing git_sha, config_hash, or wall_clock.
This is the primary regression guard against ever shipping fake results again.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModel

from lwff.data.glue import GLUE_NUM_CLASSES, build_glue_loaders
from lwff.models import get_model_class
from lwff.train.loop import TrainConfig, train_one_run
from lwff.train.seed import set_seed


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent.parent, text=True
        ).strip()
    except Exception:
        return "UNKNOWN-NOT-A-GIT-REPO"


def _config_hash(config: dict) -> str:
    """Stable short hash of the resolved config (excludes wall_clock / started_at)."""
    serial = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serial.encode()).hexdigest()[:16]


def _build_model(model_name: str, backbone_name: str, num_classes: int, model_kwargs: dict):
    cls = get_model_class(model_name)
    backbone = AutoModel.from_pretrained(backbone_name)
    return cls(backbone, num_classes=num_classes, **model_kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one (model, dataset, seed) cell.")
    parser.add_argument("--model", required=True, help="Model name from MODEL_REGISTRY")
    parser.add_argument("--dataset", required=True, help="sst2|mrpc|qnli|rte|mnli|mnli_mm")
    parser.add_argument("--backbone", default="roberta-base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2.0e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--early-stop-metric", default="accuracy")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--results-root", default="results")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="1 epoch on 100 train / 100 dev examples for fast verification.",
    )
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Smoke mode: tiny subset, 1 epoch, no early stopping
    subset_train = 100 if args.smoke else None
    subset_dev = 100 if args.smoke else None
    max_epochs = 1 if args.smoke else args.max_epochs

    print(f"[run] model={args.model} dataset={args.dataset} backbone={args.backbone} seed={args.seed}")
    print(f"[run] device={device} smoke={args.smoke}")

    num_classes = GLUE_NUM_CLASSES[args.dataset]
    loaders = build_glue_loaders(
        dataset_name=args.dataset,
        backbone_name=args.backbone,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_workers=0 if args.smoke else 2,
        pin_memory=device.type == "cuda",
        subset_train=subset_train,
        subset_dev=subset_dev,
        seed=args.seed,
    )

    model = _build_model(args.model, args.backbone, num_classes, model_kwargs={})

    cfg = TrainConfig(
        max_epochs=max_epochs,
        lr=args.lr,
        early_stop_patience=args.early_stop_patience,
        early_stop_metric=args.early_stop_metric,
        amp_dtype="bfloat16" if device.type == "cuda" else "none",
    )

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    result = train_one_run(
        model=model,
        train_loader=loaders.train,
        dev_loader=loaders.dev,
        config=cfg,
        device=device,
    )
    wall_clock = time.time() - t0

    resolved_config = {
        "model": args.model,
        "dataset": args.dataset,
        "backbone": args.backbone,
        "seed": args.seed,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "max_epochs": max_epochs,
        "max_length": args.max_length,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_metric": args.early_stop_metric,
        "smoke": args.smoke,
    }
    config_hash = _config_hash(resolved_config)
    sha = _git_sha()

    run_record = {
        "git_sha": sha,
        "config_hash": config_hash,
        "started_at": started_at,
        "wall_clock_seconds": wall_clock,
        "config": resolved_config,
        "best_epoch": result.best_epoch,
        "best_dev_metrics": result.best_dev_metrics,
        "final_dev_metrics": result.final_dev_metrics,
        "history": [dataclasses.asdict(h) for h in result.history],
        "dev_predictions": result.dev_predictions,
        "dev_labels": result.dev_labels,
    }

    out_dir = Path(args.results_root) / sha / config_hash
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "run.json"
    with out_path.open("w") as f:
        json.dump(run_record, f, indent=2)
    print(f"[run] wrote {out_path}  best={result.best_dev_metrics}  wall={wall_clock:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
