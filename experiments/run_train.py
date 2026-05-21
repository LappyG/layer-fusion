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
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModel

from lwff.data.glue import GLUE_NUM_CLASSES, build_glue_loaders
from lwff.models import get_model_class
from lwff.train.loop import TrainConfig, train_one_run
from lwff.train.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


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


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open() as f:
        return yaml.safe_load(f) or {}


def _resolve_hyperparameters(args: argparse.Namespace) -> dict[str, Any]:
    """Merge CLI > model.yaml > dataset.yaml > base.yaml → single resolved dict.

    CLI values that the user did not pass come in as None (the argparse defaults
    are intentionally None). Values explicitly typed on the command line take
    precedence over any YAML file. YAML is skipped entirely under --smoke so
    `make smoke` can run with no config files present.
    """
    if args.smoke:
        return {
            "lr": args.lr if args.lr is not None else 2.0e-5,
            "batch_size": args.batch_size if args.batch_size is not None else 32,
            "max_epochs": 1,
            "max_length": args.max_length if args.max_length is not None else 128,
            "early_stop_patience": 3,
            "early_stop_metric": "accuracy",
            "model_kwargs": {},
        }

    base = _load_yaml(CONFIGS_DIR / "base.yaml")
    ds_yaml = _load_yaml(CONFIGS_DIR / "glue" / f"{args.dataset}.yaml")
    md_yaml = _load_yaml(CONFIGS_DIR / "model" / f"{args.model}.yaml")
    base_training = base.get("training", {}) if isinstance(base, dict) else {}

    def pick(name: str, default: Any) -> Any:
        cli_val = getattr(args, name.replace("-", "_"), None)
        if cli_val is not None:
            return cli_val
        # model YAML overrides dataset YAML overrides base
        for src in (md_yaml, ds_yaml, base_training):
            if name in src:
                return src[name]
        return default

    return {
        "lr": float(pick("lr", 2.0e-5)),
        "batch_size": int(pick("batch_size", 32)),
        "max_epochs": int(pick("max_epochs", 10)),
        "max_length": int(pick("max_length", 128)),
        "early_stop_patience": int(pick("early_stop_patience", 3)),
        "early_stop_metric": str(pick("early_stop_metric", "accuracy")),
        "model_kwargs": dict(md_yaml.get("model_kwargs", {})),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one (model, dataset, seed) cell.")
    parser.add_argument("--model", required=True, help="Model name from MODEL_REGISTRY")
    parser.add_argument(
        "--dataset",
        default="sst2",
        help="sst2|mrpc|qnli|rte|mnli|mnli_mm (smoke uses sst2 by default)",
    )
    parser.add_argument("--backbone", default="roberta-base")
    parser.add_argument("--seed", type=int, default=42)
    # All HP-overriding CLI flags default to None so the YAML loader can tell
    # whether the user explicitly set them.
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument("--early-stop-metric", default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--results-root", default="results")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="1 epoch on 100 train / 100 dev examples; no YAML loading.",
    )
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hp = _resolve_hyperparameters(args)

    subset_train = 100 if args.smoke else None
    subset_dev = 100 if args.smoke else None

    print(f"[run] model={args.model} dataset={args.dataset} backbone={args.backbone} seed={args.seed}")
    print(f"[run] device={device} smoke={args.smoke} hp={ {k: v for k, v in hp.items() if k != 'model_kwargs'} } kwargs={hp['model_kwargs']}")

    num_classes = GLUE_NUM_CLASSES[args.dataset]
    loaders = build_glue_loaders(
        dataset_name=args.dataset,
        backbone_name=args.backbone,
        batch_size=hp["batch_size"],
        max_length=hp["max_length"],
        num_workers=0 if args.smoke else 2,
        pin_memory=device.type == "cuda",
        subset_train=subset_train,
        subset_dev=subset_dev,
        seed=args.seed,
    )

    model = _build_model(args.model, args.backbone, num_classes, hp["model_kwargs"])

    cfg = TrainConfig(
        max_epochs=hp["max_epochs"],
        lr=hp["lr"],
        early_stop_patience=hp["early_stop_patience"],
        early_stop_metric=hp["early_stop_metric"],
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
        "lr": hp["lr"],
        "batch_size": hp["batch_size"],
        "max_epochs": hp["max_epochs"],
        "max_length": hp["max_length"],
        "early_stop_patience": hp["early_stop_patience"],
        "early_stop_metric": hp["early_stop_metric"],
        "model_kwargs": hp["model_kwargs"],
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
