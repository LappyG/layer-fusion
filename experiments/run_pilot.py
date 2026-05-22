"""Pilot sequencer with resume-on-restart.

Walks the (model, dataset, seed) matrix from a YAML config. For each cell:
  - If a `results/<sha>/<hash>/run.json` already exists for that cell's resolved
    configuration, SKIP it.
  - Otherwise, subprocess-call `experiments/run_train.py` to produce one.

The resume behavior is the key feature: Colab sessions disconnect, A100 spot
preempts. When the notebook restarts and re-runs this script, every completed
cell is detected by its existing JSON and skipped. Only the unfinished tail
re-trains. This makes a 12-hour pilot survivable across multiple Colab sessions.

Usage:
    python experiments/run_pilot.py --matrix configs/sweep/pilot.yaml
    python experiments/run_pilot.py --matrix configs/sweep/pilot.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_matrix(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def _iterate_cells(matrix: dict) -> list[dict]:
    backbone = matrix.get("backbone", "roberta-base")
    cells: list[dict] = []
    for dataset in matrix["datasets"]:
        for model in matrix["models"]:
            for seed in matrix["seeds"]:
                cells.append(
                    {"model": model, "dataset": dataset, "seed": seed, "backbone": backbone}
                )
    return cells


def _find_existing_run(results_root: Path, cell: dict) -> Path | None:
    """Return a run.json that already covers this cell, or None.

    Matches on the four fields that define a cell: (model, dataset, backbone, seed).
    Any other config differences (lr, batch_size, ...) are ignored — if a JSON
    with the matching cell coordinates exists, we trust the prior run.
    """
    if not results_root.is_dir():
        return None
    for run_json in results_root.rglob("run.json"):
        try:
            record = json.loads(run_json.read_text())
        except Exception:
            continue
        c = record.get("config", {})
        if (
            c.get("model") == cell["model"]
            and c.get("dataset") == cell["dataset"]
            and c.get("backbone") == cell["backbone"]
            and c.get("seed") == cell["seed"]
            and not c.get("smoke", False)
        ):
            return run_json
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a (model, dataset, seed) sweep with resume.")
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true", help="List planned commands; do not run.")
    parser.add_argument(
        "--stop-on-failure",
        action="store_true",
        help="Abort the whole sweep on the first failed cell (default: continue).",
    )
    args = parser.parse_args(argv)

    matrix = _load_matrix(args.matrix)
    cells = _iterate_cells(matrix)
    print(f"[pilot] matrix={args.matrix.name} cells={len(cells)} results_root={args.results_root}")

    completed = 0
    skipped = 0
    failed = 0
    started = time.time()

    for i, cell in enumerate(cells, 1):
        tag = f"{cell['model']}/{cell['dataset']}/seed{cell['seed']}"
        existing = _find_existing_run(args.results_root, cell)
        if existing is not None:
            print(f"[{i:>3}/{len(cells)}] SKIP  {tag:<45} {existing.relative_to(REPO_ROOT)}")
            skipped += 1
            continue
        if args.dry_run:
            print(f"[{i:>3}/{len(cells)}] DRY   {tag}")
            continue

        cmd = [
            args.python, "-u",  # unbuffered so Colab shows output in real time
            str(REPO_ROOT / "experiments" / "run_train.py"),
            "--model", cell["model"],
            "--dataset", cell["dataset"],
            "--backbone", cell["backbone"],
            "--seed", str(cell["seed"]),
            "--results-root", str(args.results_root),
        ]
        cell_started = time.time()
        print(f"[{i:>3}/{len(cells)}] RUN   {tag}")
        sys.stdout.flush()
        proc = subprocess.run(cmd, cwd=REPO_ROOT)
        elapsed = time.time() - cell_started
        if proc.returncode != 0:
            failed += 1
            print(f"[{i:>3}/{len(cells)}] FAIL  {tag}  (exit {proc.returncode}, {elapsed:.0f}s)")
            if args.stop_on_failure:
                break
        else:
            completed += 1
            print(f"[{i:>3}/{len(cells)}] DONE  {tag}  ({elapsed:.0f}s)")

    total = time.time() - started
    print(
        f"[pilot] summary: {completed} new, {skipped} skipped, {failed} failed "
        f"({total/60:.1f} min wall-clock)"
    )
    return 1 if failed and args.stop_on_failure else 0


if __name__ == "__main__":
    sys.exit(main())
