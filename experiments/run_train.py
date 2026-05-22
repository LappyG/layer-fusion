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
from lwff.eval.attn_entropy import collect_attention_entropy
from lwff.eval.cka import cka_matrix
from lwff.eval.svd import effective_rank, normalized_spectrum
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


def _maybe_pool(x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Token-mean-pool (B, N, D) -> (B, D) using the binary attention mask."""
    mask = attention_mask.unsqueeze(-1).to(x.dtype).expand_as(x)
    return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


@torch.no_grad()
def _compute_post_training_diagnostics(
    model,
    dev_loader,
    device: torch.device,
    max_examples: int = 2000,
    compute_attn_entropy: bool = False,
    max_attn_batches: int = 256,
) -> dict:
    """Compute CKA across (h_early, h_mid, h_late) and SVD spectra of CP/highway weights.

    These two numbers (CKA for tensor_fused vs residual_highway; SVD effective rank
    of CP factors) are the empirical measurements that test the collapse conjecture.
    Without them the pilot has no signal on the most important claim of the paper.

    Runs after the best-checkpoint state has been restored inside train_one_run, so
    the diagnostics reflect the reported (best-dev-metric) checkpoint, not the final-
    epoch checkpoint.

    Args:
        compute_attn_entropy: if True, run a second pass with output_attentions=True
            to collect per-batch Shannon entropy of the backbone's attention weights.
            This is ~30 % slower per batch and adds ~2–5 min/model on A100; disabled
            by default for the 81-cell pilot but enabled for the full Phase-3 sweep
            via ``--attn-entropy``.
    """
    out: dict = {}
    model.eval()

    h_early_list: list[torch.Tensor] = []
    h_mid_list: list[torch.Tensor] = []
    h_late_list: list[torch.Tensor] = []
    seen = 0
    for batch in dev_loader:
        if seen >= max_examples:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        _, diag = model(input_ids, attention_mask)
        h_late_list.append(_maybe_pool(diag["h_late"], attention_mask).float().cpu())
        if "h_early" in diag and "h_mid" in diag:
            h_early_list.append(_maybe_pool(diag["h_early"], attention_mask).float().cpu())
            h_mid_list.append(_maybe_pool(diag["h_mid"], attention_mask).float().cpu())
        seen += input_ids.size(0)

    if h_early_list:
        h_early_all = torch.cat(h_early_list, dim=0)[:max_examples]
        h_mid_all = torch.cat(h_mid_list, dim=0)[:max_examples]
        h_late_all = torch.cat(h_late_list, dim=0)[:max_examples]
        if h_late_all.size(0) >= 4:  # HSIC1 requires n >= 4
            M = cka_matrix([h_early_all, h_mid_all, h_late_all])
            out["cka_matrix"] = M.tolist()
            out["cka_early_late"] = float(M[0, 2])
            out["cka_early_mid"] = float(M[0, 1])
            out["cka_mid_late"] = float(M[1, 2])
            out["cka_num_examples"] = int(h_late_all.size(0))

    # SVD of CP factors (residual_highway and tensor_fused only) and the linear-highway
    # projection (residual_highway only). Cheap — sub-second per matrix.
    fusion = getattr(model, "fusion", None)
    if fusion is not None:
        for name in ("W_early", "W_mid", "W_late"):
            W = getattr(fusion, name, None)
            if W is not None:
                spec = normalized_spectrum(W).tolist()
                out[f"svd_spectrum_{name}"] = spec
                out[f"effective_rank_{name}"] = effective_rank(W)
    linear_highway = getattr(model, "linear_highway", None)
    if linear_highway is not None:
        out["svd_spectrum_linear_highway"] = normalized_spectrum(linear_highway.weight).tolist()
        out["effective_rank_linear_highway"] = effective_rank(linear_highway.weight)

    # Gate alpha if applicable
    gate = getattr(model, "triadic_gate", None)
    if gate is not None:
        out["gate_alpha_final"] = float(gate.detach().item())

    # Attention entropy — opt-in only (--attn-entropy flag) because output_attentions=True
    # is significantly slower and storage-heavy for the 81-cell pilot. Enabled for the
    # full Phase-3 sweep to produce the KDE plot in the paper.
    if compute_attn_entropy:
        try:
            entropy_samples = collect_attention_entropy(
                model, dev_loader, device, max_batches=max_attn_batches
            )
            out["attn_entropy_samples"] = entropy_samples
            out["attn_entropy_mean"] = float(sum(entropy_samples) / len(entropy_samples))
            out["attn_entropy_batches"] = len(entropy_samples)
        except Exception as e:
            out["attn_entropy_error"] = f"{type(e).__name__}: {e}"

    return out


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
    parser.add_argument(
        "--attn-entropy",
        action="store_true",
        default=False,
        help=(
            "Collect Shannon entropy of backbone attention weights post-training "
            "(adds ~2-5 min/model on A100). Disabled by default for the 81-cell "
            "pilot; enable for the full Phase-3 sweep."
        ),
    )
    parser.add_argument(
        "--save-checkpoint",
        action="store_true",
        default=False,
        help=(
            "Save best model state dict to results/<sha>/<hash>/checkpoint_best.pt. "
            "~500 MB per run on disk. Disabled by default for Colab/Drive runs."
        ),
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

    # Post-training diagnostics on the best-checkpoint model (restored inside train_one_run).
    # Skipped under --smoke because the model has barely trained on 100 examples.
    diagnostics: dict = {}
    if not args.smoke:
        try:
            diagnostics = _compute_post_training_diagnostics(
                model,
                loaders.dev,
                device,
                compute_attn_entropy=args.attn_entropy,
            )
            print(
                f"[run] diagnostics: cka_early_late={diagnostics.get('cka_early_late', 'NA')} "
                f"gate_alpha_final={diagnostics.get('gate_alpha_final', 'NA')}"
                + (f" attn_entropy_mean={diagnostics['attn_entropy_mean']:.4f}"
                   if "attn_entropy_mean" in diagnostics else "")
            )
        except Exception as e:
            print(f"[run] WARNING: post-training diagnostics failed: {type(e).__name__}: {e}")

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
        "diagnostics": diagnostics,
    }

    out_dir = Path(args.results_root) / sha / config_hash
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "run.json"
    with out_path.open("w") as f:
        json.dump(run_record, f, indent=2)
    print(f"[run] wrote {out_path}  best={result.best_dev_metrics}  wall={wall_clock:.1f}s")

    # Optional checkpoint — off by default (Drive storage cost).
    # Enable with --save-checkpoint for post-hoc diagnostic reruns.
    if args.save_checkpoint:
        ckpt_path = out_dir / "checkpoint_best.pt"
        torch.save(model.state_dict(), ckpt_path)
        size_mb = ckpt_path.stat().st_size / 1024 / 1024
        print(f"[run] saved checkpoint {ckpt_path}  ({size_mb:.0f} MB)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
