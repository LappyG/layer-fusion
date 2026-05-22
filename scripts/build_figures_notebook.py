"""Build notebooks/figures.ipynb — publication figures from results/*.

Run after the pilot has produced run.json files:

    python scripts/build_figures_notebook.py

The notebook reads ../results/ only — no training code whatsoever.
"""

from __future__ import annotations

import json
import pathlib
import uuid

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "notebooks" / "figures.ipynb"


def cell(cell_type: str, source: str) -> dict:
    c = {
        "cell_type": cell_type,
        "id": str(uuid.uuid4()),
        "metadata": {},
        "source": [line + "\n" for line in source.rstrip("\n").split("\n")],
    }
    if cell_type == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c


def build() -> dict:
    cells = []

    # ── 0: title ──────────────────────────────────────────────────────────────
    cells.append(cell("markdown", """\
# LWFF — Publication Figures

Reads `../results/*/*/run.json` produced by `experiments/run_train.py`.
**No training happens here.** Run `make gate && python experiments/run_pilot.py` first.

Figures produced:
1. Accuracy / F1 bar charts (all 9 models × datasets)
2. Debiased CKA heatmaps (`tensor_fused` vs `residual_highway`)
3. SVD spectra of trained fusion-layer weights
4. Gate-α trajectory over epochs
5. Decision-criteria verdict table (the 3 go/no-go numbers)"""))

    # ── 1: imports & data loading ─────────────────────────────────────────────
    cells.append(cell("code", """\
import json
import pathlib
import statistics
import warnings
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})

RESULTS_ROOT = pathlib.Path("../results")
FIGS_DIR = pathlib.Path("../paper/figures")
FIGS_DIR.mkdir(parents=True, exist_ok=True)


def load_runs(root=RESULTS_ROOT):
    runs = []
    for p in sorted(root.rglob("run.json")):
        try:
            r = json.loads(p.read_text())
        except Exception as e:
            warnings.warn(f"Skip {p}: {e}")
            continue
        if r.get("config", {}).get("smoke", False):
            continue  # exclude smoke-test cells
        runs.append(r)
    return runs


runs = load_runs()
print(f"Loaded {len(runs)} non-smoke run records.")
if not runs:
    raise RuntimeError("No results found. Run the pilot first.")

# Build per-cell summary: (model, dataset, backbone) -> list of seed dicts
summary = defaultdict(list)
for r in runs:
    cfg = r["config"]
    k = (cfg["model"], cfg["dataset"], cfg["backbone"])
    diag = r.get("diagnostics") or {}
    summary[k].append({
        "seed":          cfg["seed"],
        "accuracy":      r["best_dev_metrics"].get("accuracy", float("nan")),
        "f1":            r["best_dev_metrics"].get("f1", float("nan")),
        "cka_early_late": diag.get("cka_early_late"),
        "cka_matrix":    diag.get("cka_matrix"),
    })

datasets  = sorted({k[1] for k in summary})
backbones = sorted({k[2] for k in summary})
print(f"Datasets: {datasets}")
print(f"Backbones: {backbones}")
print(f"Summary cells: {len(summary)}")"""))

    # ── 2: accuracy / F1 bar charts ───────────────────────────────────────────
    cells.append(cell("markdown", "## Figure 1 — Accuracy & F1 across models and datasets"))

    cells.append(cell("code", """\
MODEL_ORDER = [
    "monolithic", "linear_concat", "weighted_pool",
    "layerdrop", "scalearn", "scalearn_unfrozen",
    "layer_attention_fusion", "tensor_fused", "residual_highway",
]
MODEL_LABELS = {
    "monolithic":            "Mono",
    "linear_concat":         "LinConcat",
    "weighted_pool":         "WtPool",
    "layerdrop":             "LayerDrop",
    "scalearn":              "ScaLearn",
    "scalearn_unfrozen":     "ScaLearn†",
    "layer_attention_fusion":"LayerAttn",
    "tensor_fused":          "TensorFused",
    "residual_highway":      "ResidualHwy★",
}
COLORS = sns.color_palette("colorblind", n_colors=9)
MODEL_COLOR = dict(zip(MODEL_ORDER, COLORS))

for backbone in backbones:
    for metric in ("accuracy", "f1"):
        fig, axes = plt.subplots(
            1, len(datasets), figsize=(4.5 * len(datasets), 4.5), sharey=True
        )
        if len(datasets) == 1:
            axes = [axes]
        for ax, ds in zip(axes, datasets):
            for i, model in enumerate(MODEL_ORDER):
                seeds = summary.get((model, ds, backbone), [])
                vals = [s[metric] for s in seeds
                        if s[metric] is not None and not np.isnan(s[metric])]
                if not vals:
                    continue
                mu = np.mean(vals)
                se = np.std(vals, ddof=0) / np.sqrt(len(vals)) if len(vals) > 1 else 0
                ax.bar(i, mu, yerr=se, capsize=3,
                       color=MODEL_COLOR[model], alpha=0.85)
            ax.set_title(ds.upper(), fontsize=12)
            ax.set_xticks(range(len(MODEL_ORDER)))
            ax.set_xticklabels(
                [MODEL_LABELS[m] for m in MODEL_ORDER],
                rotation=40, ha="right", fontsize=8,
            )
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
            ax.set_ylabel("Dev " + metric)
        fig.suptitle(f"{metric.upper()} — {backbone}", fontsize=13, y=1.02)
        fig.tight_layout()
        fname = FIGS_DIR / f"fig_accuracy_{metric}_{backbone.replace('/', '-')}.pdf"
        fig.savefig(fname)
        print(f"Saved {fname}")
        plt.show()"""))

    # ── 3: CKA heatmaps ───────────────────────────────────────────────────────
    cells.append(cell("markdown", """\
## Figure 2 — Debiased CKA heatmaps

CKA(early, late) operationalizes the representational-collapse conjecture:
- **tensor_fused** target ≥ 0.90 (layers forced into alignment)
- **residual_highway** target < 0.85 (linear highway preserves diversity)"""))

    cells.append(cell("code", """\
FOCUS_MODELS = ("tensor_fused", "residual_highway")
LAYER_LABELS = ["Early (L/3)", "Mid (2L/3)", "Late (L)"]

for ds in datasets:
    for backbone in backbones:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
        any_data = False
        for ax, model in zip(axes, FOCUS_MODELS):
            mats = [
                np.array(s["cka_matrix"])
                for s in summary.get((model, ds, backbone), [])
                if s.get("cka_matrix") is not None
            ]
            if not mats:
                ax.set_title(f"{MODEL_LABELS[model]}\\n(no data)")
                ax.axis("off")
                continue
            any_data = True
            avg = np.mean(mats, axis=0)
            el  = avg[0, 2]
            sns.heatmap(
                avg, ax=ax, vmin=0, vmax=1, annot=True, fmt=".3f",
                xticklabels=LAYER_LABELS, yticklabels=LAYER_LABELS,
                cmap="YlOrRd", linewidths=0.5,
            )
            ax.set_title(
                f"{MODEL_LABELS[model]}\\n"
                f"CKA(early,late)={el:.3f}  (n={len(mats)} seeds)",
                fontsize=10,
            )
        if any_data:
            fig.suptitle(f"CKA heatmaps — {ds.upper()} / {backbone}", fontsize=12)
            fig.tight_layout()
            fname = FIGS_DIR / f"fig_cka_{ds}_{backbone.replace('/', '-')}.pdf"
            fig.savefig(fname)
            print(f"Saved {fname}")
            plt.show()
        plt.close(fig)"""))

    # ── 4: SVD spectra ────────────────────────────────────────────────────────
    cells.append(cell("markdown", "## Figure 3 — SVD spectra of fusion-layer weights"))

    cells.append(cell("code", """\
SPECTRUM_KEYS = [
    ("svd_spectrum_W_early",        "W_early"),
    ("svd_spectrum_W_mid",          "W_mid"),
    ("svd_spectrum_W_late",         "W_late"),
    ("svd_spectrum_linear_highway", "linear_highway"),
]

for ds in ("sst2",):
    for backbone in backbones:
        for model in FOCUS_MODELS:
            spectra: dict[str, list] = {label: [] for _, label in SPECTRUM_KEYS}
            for r in runs:
                cfg = r["config"]
                if (cfg["model"] != model
                        or cfg["dataset"] != ds
                        or cfg["backbone"] != backbone):
                    continue
                diag = r.get("diagnostics") or {}
                for key, label in SPECTRUM_KEYS:
                    if key in diag:
                        spectra[label].append(diag[key])
            present = [(lbl, vs) for lbl, vs in spectra.items() if vs]
            if not present:
                print(f"  {model}/{ds}/{backbone}: no SVD spectra")
                continue
            fig, axes = plt.subplots(1, len(present), figsize=(4 * len(present), 3.5))
            if len(present) == 1:
                axes = [axes]
            for ax, (label, seed_specs) in zip(axes, present):
                arr = np.array([s[:64] for s in seed_specs])
                mu  = arr.mean(axis=0)
                std = arr.std(axis=0) if len(arr) > 1 else np.zeros_like(mu)
                xs  = np.arange(1, len(mu) + 1)
                ax.plot(xs, mu, linewidth=1.5)
                ax.fill_between(xs, mu - std, mu + std, alpha=0.25)
                ax.set_xlabel("Singular value rank")
                ax.set_ylabel("Normalised magnitude")
                ax.set_title(label, fontsize=10)
            fig.suptitle(
                f"SVD spectra — {MODEL_LABELS[model]} / {ds.upper()} / {backbone}",
                fontsize=11,
            )
            fig.tight_layout()
            fname = FIGS_DIR / f"fig_svd_{model}_{ds}_{backbone.replace('/', '-')}.pdf"
            fig.savefig(fname)
            print(f"Saved {fname}")
            plt.show()
            plt.close(fig)"""))

    # ── 5: gate-alpha trajectory ───────────────────────────────────────────────
    cells.append(cell("markdown", """\
## Figure 4 — Gate-α trajectory

The gate scalar α (init 0.1) controls the CP-triadic stream weight relative
to the linear highway. Near-zero movement means the model prefers the highway,
which is consistent with the collapse conjecture (the CP stream provides
little additional signal over a diversified representation)."""))

    cells.append(cell("code", """\
for ds in datasets:
    for backbone in backbones:
        gate_trajectories = []
        for r in runs:
            cfg = r["config"]
            if (cfg["model"] != "residual_highway"
                    or cfg["dataset"] != ds
                    or cfg["backbone"] != backbone):
                continue
            alphas = [
                ep["gate_alpha"]
                for ep in r.get("history", [])
                if ep.get("gate_alpha") is not None
            ]
            if alphas:
                gate_trajectories.append((cfg["seed"], alphas))
        if not gate_trajectories:
            print(f"No gate-alpha data for residual_highway/{ds}/{backbone}")
            continue
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for seed, alphas in sorted(gate_trajectories):
            ax.plot(range(1, len(alphas) + 1), alphas,
                    marker="o", ms=3, alpha=0.75, label=f"seed {seed}")
        ax.axhline(0.1, ls="--", lw=0.8, color="grey", label="init (0.1)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("α (triadic gate)")
        ax.set_title(
            f"Gate-α — residual_highway / {ds.upper()} / {backbone}", fontsize=10
        )
        ax.legend(fontsize=8)
        fig.tight_layout()
        fname = FIGS_DIR / f"fig_gate_alpha_{ds}_{backbone.replace('/', '-')}.pdf"
        fig.savefig(fname)
        print(f"Saved {fname}")
        plt.show()
        plt.close(fig)"""))

    # ── 6: decision criteria ──────────────────────────────────────────────────
    cells.append(cell("markdown", """\
## Decision criteria — go / no-go on more compute

| # | Criterion | Target |
|---|-----------|--------|
| 1 | CKA(L/3, L) for `tensor_fused` on SST-2 | ≥ 0.90 |
| 2 | CKA(L/3, L) for `residual_highway` on SST-2 | < 0.85 |
| 3 | `residual_highway` acc − `linear_concat` acc on SST-2 | > 0, p < 0.01 |

Run `experiments/aggregate.py` for the paired-bootstrap p-value on criterion 3."""))

    cells.append(cell("code", """\
def cka_vals(model, ds, bb="roberta-base"):
    return [
        s["cka_early_late"]
        for s in summary.get((model, ds, bb), [])
        if s.get("cka_early_late") is not None
    ]

def acc_vals(model, ds, bb="roberta-base"):
    return [
        s["accuracy"]
        for s in summary.get((model, ds, bb), [])
        if s.get("accuracy") is not None and not np.isnan(s["accuracy"])
    ]

print("=" * 65)
print("DECISION CRITERIA — pilot (RoBERTa-base, SST-2)")
print("=" * 65)
verdicts = []

# 1 — collapse conjecture
tf_cka = cka_vals("tensor_fused", "sst2")
if tf_cka:
    c1 = statistics.mean(tf_cka)
    v  = c1 >= 0.90
    verdicts.append(v)
    print(f"  1. CKA(L/3,L) tensor_fused:     {c1:.4f}  (>=0.90)  -> {'PASS' if v else 'FAIL'}")
else:
    print("  1. CKA(L/3,L) tensor_fused:     -- (no data yet)")

# 2 — fix works
rh_cka = cka_vals("residual_highway", "sst2")
if rh_cka:
    c2 = statistics.mean(rh_cka)
    v  = c2 < 0.85
    verdicts.append(v)
    print(f"  2. CKA(L/3,L) residual_highway: {c2:.4f}  (<0.85)   -> {'PASS' if v else 'FAIL'}")
else:
    print("  2. CKA(L/3,L) residual_highway: -- (no data yet)")

# 3 — accuracy advantage
rh_acc = acc_vals("residual_highway", "sst2")
lc_acc = acc_vals("linear_concat",    "sst2")
if rh_acc and lc_acc:
    diff = statistics.mean(rh_acc) - statistics.mean(lc_acc)
    v    = diff > 0
    verdicts.append(v)
    rh_std = statistics.stdev(rh_acc) if len(rh_acc) > 1 else 0
    lc_std = statistics.stdev(lc_acc) if len(lc_acc) > 1 else 0
    print(f"  3. ResidualHwy - LinConcat:     {diff:+.4f}  (>0)      -> {'PASS' if v else 'FAIL'}")
    print(f"     rh={statistics.mean(rh_acc):.4f}+-{rh_std:.4f},  "
          f"lc={statistics.mean(lc_acc):.4f}+-{lc_std:.4f}")
    print("     Run experiments/aggregate.py for the paired-bootstrap p-value.")
else:
    print("  3. ResidualHwy - LinConcat:     -- (need both models' results)")

print("=" * 65)
if verdicts and all(verdicts):
    print("-> ALL direction checks PASS.")
    print("   Confirm p<0.01 via aggregate.py, then scale up (QNLI/MNLI/roberta-large).")
elif verdicts:
    print(f"-> {sum(verdicts)}/{len(verdicts)} direction checks pass.")
    print("   Re-read paper/LIMITATIONS.md and reframe before spending more compute.")
else:
    print("-> Pilot still running — re-run this cell when results are complete.")"""))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    nb = build()
    OUTPUT_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    n_code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
    print(f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}: "
          f"{len(nb['cells'])} cells ({n_code} code)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
