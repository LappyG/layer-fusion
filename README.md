# LWFF — Layer-Wise Feature Fusion in Transformers

Ablation study of 8 layer-fusion architectures on GLUE, with a proposed novel method
(**Parallel Residual Highway Tensor Fusion**) addressing representational collapse
in CP triadic tensor fusion.

> **Status:** Phase 1 (repo restructure). No models, training, or results yet — those
> arrive in Phase 2 and Phase 3. The legacy notebook code (which used simulated
> results) is preserved for provenance under `archive/legacy/` and is **not** the
> source of truth for any claims in this project.

## Why this rewrite

The original code at `archive/legacy/scripts/build_great_one_notebook.py:658` swapped
real training for a hardcoded simulated-results dict under `FAST_DRY_RUN`. Every
result JSON in `archive/legacy/results/` is a dump of those fake numbers; CKA
matrices, SVD curves, and attention-entropy plots were generated from `torch.randn()`
mocks. This rewrite deletes the simulation path and only runs real training.

See `/Users/mananawasthi/.claude/plans/how-will-you-fix-composed-anchor.md` for the
full fix plan.

## Layout

```
src/lwff/         importable package (models, data, train, eval, stats)
configs/          YAML configs for backbones, datasets, models, sweeps
experiments/      run_train.py, run_sweep.py, run_diagnostics.py, aggregate.py
tests/            pytest suite — gates A100 spend (see Makefile target `smoke`)
notebooks/        figures.ipynb (reads results/ only; no training in notebooks)
paper/            main.tex, references.bib, LIMITATIONS.md
results/          gitignored, per-run JSON + checkpoints
archive/legacy/   original notebook code, preserved for provenance only
```

## Install

```bash
make install-dev
```

## Sanity check before any A100 run

```bash
make verify-no-simulation   # grep guard: no FAST_DRY_RUN code in src/
make test                   # unit tests for models, CKA, LayerDrop, gate-α
make smoke                  # 1 epoch on 100 SST-2 examples for every model
```

Or run all three at once: `make gate`.

Only after the gate passes should `experiments/run_train.py` be launched on the cluster.

## Run the pilot on Colab

Single-file workflow:

1. `make colab-notebook` — regenerates `Layer_Fusion_Pilot.ipynb` from current `src/`
2. Upload `Layer_Fusion_Pilot.ipynb` to https://colab.research.google.com (File → Upload notebook)
3. Runtime → Change runtime type → **A100 GPU**
4. Run all cells

The notebook bundles the entire `lwff` package (no GitHub clone needed), mounts Google Drive for resume-on-disconnect persistence, runs the 81-cell pilot, and prints the three decision criteria with pass/fail verdicts. Expected wall-clock: 7–8 hours on A100.

Regenerate the notebook after any source change so it stays in sync.
