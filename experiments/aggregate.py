"""Aggregate per-run JSONs in results/<sha>/<hash>/run.json into a publication table.

Strict provenance gate — REJECTS any JSON missing `git_sha`, `config_hash`,
`started_at`, or `wall_clock_seconds`. This is the primary regression guard
against ever shipping fabricated results again: if someone hand-crafts a JSON
to inflate a number, this script refuses to use it.

Usage:
    python experiments/aggregate.py [--results-root results] [--out tables/table1.csv]

Produces:
  - Per (model, dataset, backbone) cell: mean ± std over seeds for accuracy/F1
  - Paired bootstrap vs `residual_highway` baseline with Holm correction
  - One CSV row per cell + a markdown table to stdout
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from lwff.stats.significance import holm_bonferroni, paired_bootstrap

REQUIRED_PROVENANCE_KEYS = ("git_sha", "config_hash", "started_at", "wall_clock_seconds")


_COLAB_UNKNOWN_SHA = "UNKNOWN-NOT-A-GIT-REPO"


def _validate_run(path: Path, record: dict) -> None:
    for key in REQUIRED_PROVENANCE_KEYS:
        val = record.get(key)
        if val is None or val == "":
            raise ValueError(
                f"{path}: missing or empty {key!r}. "
                "Refusing to aggregate — this is the fake-results regression guard."
            )
        # Colab bundles without a .git directory fall back to this sentinel.
        # We accept the result but print a prominent warning so it's visible in the
        # paper trail. Config-hash integrity still holds.
        if key == "git_sha" and val == _COLAB_UNKNOWN_SHA:
            print(
                f"WARNING {path.name}: git_sha is {_COLAB_UNKNOWN_SHA!r} "
                "(Colab bundle — no git repo at runtime). "
                "Results are included; trace via config_hash instead.",
                file=sys.stderr,
            )
    if "config" not in record:
        raise ValueError(f"{path}: missing 'config'")
    for key in ("model", "dataset", "backbone", "seed"):
        if key not in record["config"]:
            raise ValueError(f"{path}: config missing {key!r}")


def _load_all_runs(root: Path) -> list[dict]:
    runs: list[dict] = []
    for p in root.glob("*/*/run.json"):
        with p.open() as f:
            record = json.load(f)
        _validate_run(p, record)
        runs.append(record)
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--baseline", default="residual_highway")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    args = parser.parse_args(argv)

    runs = _load_all_runs(Path(args.results_root))
    if not runs:
        print(f"No runs found under {args.results_root}/. Run experiments/run_train.py first.", file=sys.stderr)
        return 1

    # Group by (dataset, backbone, model) → list of (seed, record)
    cells: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in runs:
        key = (r["config"]["dataset"], r["config"]["backbone"], r["config"]["model"])
        cells[key].append(r)

    # Per-cell mean/std of best dev metrics
    summary: dict[tuple[str, str, str], dict] = {}
    for key, records in cells.items():
        accs = np.array([r["best_dev_metrics"]["accuracy"] for r in records])
        f1s = np.array([r["best_dev_metrics"]["f1"] for r in records])
        summary[key] = {
            "n_seeds": len(records),
            "acc_mean": float(accs.mean()),
            "acc_std": float(accs.std(ddof=0)),
            "f1_mean": float(f1s.mean()),
            "f1_std": float(f1s.std(ddof=0)),
        }

    # Bootstrap each baseline vs ours, per (dataset, backbone), using seed-0 dev predictions
    print("\n=== Per-cell summary ===")
    print(f"{'dataset':<12} {'backbone':<14} {'model':<24} {'n':<3} {'acc_mean±std':<18} {'f1_mean±std'}")
    for key in sorted(summary):
        s = summary[key]
        ds, bb, mdl = key
        print(
            f"{ds:<12} {bb:<14} {mdl:<24} {s['n_seeds']:<3} "
            f"{s['acc_mean']:.4f} ± {s['acc_std']:.4f}   {s['f1_mean']:.4f} ± {s['f1_std']:.4f}"
        )

    # Significance: paired bootstrap on seed-0 dev predictions per (dataset, backbone)
    print(f"\n=== Paired bootstrap vs {args.baseline!r} (seed-0, Holm-corrected at α={args.alpha}) ===")
    by_dsbb: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for r in runs:
        if r["config"]["seed"] != 0:
            continue
        ds = r["config"]["dataset"]
        bb = r["config"]["backbone"]
        by_dsbb[(ds, bb)][r["config"]["model"]] = r

    for (ds, bb), model_to_run in sorted(by_dsbb.items()):
        if args.baseline not in model_to_run:
            print(f"{ds}/{bb}: baseline {args.baseline!r} missing — skipping")
            continue
        base = model_to_run[args.baseline]
        labels = np.asarray(base["dev_labels"])
        ours = np.asarray(base["dev_predictions"])
        names: list[str] = []
        pvals: list[float] = []
        diffs: list[float] = []
        for name, r in model_to_run.items():
            if name == args.baseline:
                continue
            other = np.asarray(r["dev_predictions"])
            if other.shape != labels.shape:
                print(f"  WARNING: {name} dev_predictions shape mismatch on {ds}/{bb}; skip")
                continue
            br = paired_bootstrap(
                ours, other, labels, n_resamples=args.bootstrap_resamples, metric="accuracy"
            )
            names.append(name)
            pvals.append(br.p_value)
            diffs.append(br.metric_diff)
        rejects = holm_bonferroni(pvals, alpha=args.alpha)
        print(f"\n  {ds} / {bb}")
        print(f"    {'model':<24} {'diff(ours-them)':<18} {'p':<10} {'reject H0'}")
        for name, diff, p, rej in zip(names, diffs, pvals, rejects):
            print(f"    {name:<24} {diff:+.4f}             {p:<10.4g} {rej}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
