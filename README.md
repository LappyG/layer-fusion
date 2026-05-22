# LWFF — Layer-Wise Feature Fusion in Transformers

An empirical comparison of 9 layer-fusion architectures on GLUE sentence
classification, plus an honest record of a conjecture that **did not hold up**
when tested with real training.

## Summary of findings

> The original notebook (now in `archive/legacy/`) claimed a novel architecture
> ("Parallel Residual Highway Tensor Fusion") solved a representational-collapse
> problem in CP triadic tensor fusion. An audit found the results were generated
> by a `FAST_DRY_RUN` branch that returned a hardcoded dict of fake per-seed
> accuracies — no model was ever actually trained.
>
> This repository rewrites the codebase, deletes the simulation path, and runs
> the experiment for real on Colab A100. **The conjecture failed.**

### Pilot results (27 real training runs — SST-2, RoBERTa-base, 3 seeds)

| Model | Dev accuracy | Notes |
|---|---|---|
| monolithic             | 0.9450 ± 0.0023 | |
| linear_concat          | 0.9438 ± 0.0041 | strong simple baseline |
| tensor_fused           | 0.9427 ± 0.0030 | pure CP triadic |
| residual_highway       | 0.9421 ± 0.0008 | the "novel" model |
| layer_attention_fusion | 0.9407 ± 0.0029 | |
| layerdrop              | 0.9404 ± 0.0041 | Fan et al. 2020 |
| weighted_pool          | 0.9396 ± 0.0018 | ELMo-style |
| scalearn_unfrozen      | 0.9388 ± 0.0033 | |
| scalearn (frozen)      | 0.8914 ± 0.0018 | only outlier |

All raw run records live under [`results/colab-pilot/`](results/colab-pilot/)
and were produced by `experiments/run_train.py` on a Colab A100. They are
publicly verifiable — every number in the table above can be reproduced from
the JSON files.

### Three pre-registered decision criteria

| # | Criterion | Result | Verdict |
|---|---|---|---|
| 1 | CKA(early, late) for `tensor_fused` ≥ 0.90 | 0.21 | FAIL |
| 2 | CKA(early, late) for `residual_highway` < 0.85 | 0.20 | PASS (trivially — all models ≈ 0.20) |
| 3 | residual_highway acc > linear_concat acc | −0.0017 | FAIL |

**Interpretation.** Inter-layer CKA hovers around 0.20 *for every model*, not
just `tensor_fused`. Backbone fine-tuning produces diverse layer representations
regardless of fusion strategy — there is no collapse to fix. SVD effective rank
of the CP factors stays at the full rank budget (32 / 32), confirming no
weight-space collapse either. The "novel" residual-highway model lands 0.17 %
*behind* simple linear concatenation. The CP-triadic gate α stays at its
initialisation (≈ 0.1) throughout training, meaning the model never learns to
use the triadic stream.

The honest read: **on SST-2 with RoBERTa-base, the choice of layer-fusion
architecture does not matter much**, and the only intervention that
meaningfully changes the outcome is freezing the backbone (ScaLearn-frozen:
−5.4 points).

## Why the conjecture failed

1. **The theoretical argument ignored LayerNorm.** The original "proof" of
   collapse assumed bare elementwise products in CP fusion. Real CP-triadic
   fusion contains `F.normalize` + a `LayerNorm` that prevents the vanishing-
   gradient pathway the argument relied on.
2. **SST-2 is too easy to exhibit a failure mode.** All architectures land
   within a 0.6 % band — there is no signal pressure that would force any
   model into the predicted bad equilibrium.

## What this repo contains

```
src/lwff/             importable package (models, data, train, eval, stats)
configs/              YAML configs for backbones, datasets, models, sweeps
experiments/          run_train.py, run_pilot.py, aggregate.py
tests/                27-test pytest suite (CKA, LayerDrop, gate-α, no-simulation guard)
notebooks/            figures.ipynb (reads results/ only; no training)
paper/                main.tex, references.bib, LIMITATIONS.md
results/colab-pilot/  the 27 real run.json files from the A100 pilot
archive/legacy/       original notebook code with FAST_DRY_RUN — preserved for provenance
Layer_Fusion_Pilot.ipynb   single-file Colab notebook (self-contained)
```

## Reproducing the pilot

```bash
make install-dev         # install runtime + dev deps
make gate                # no-simulation grep + pytest + 1-epoch smoke
                         # this MUST pass before any GPU spend
```

On Colab:
1. Upload `Layer_Fusion_Pilot.ipynb` to https://colab.research.google.com
2. Runtime → Change runtime type → **A100 GPU**
3. Run all cells

Wall-clock: ~3 h on A100 for the SST-2 portion (27 cells). The full 81-cell
pilot (SST-2 + MRPC + RTE) takes 7–8 h.

## What stays from this project

Even though the headline claim did not survive contact with real training,
what the rewrite produced *is* reproducible and worth keeping:

- A clean importable package with 9 working fusion-model implementations,
  each cited to its actual source where one exists (LayerDrop → Fan 2020;
  ScaLearn → Tian 2024; LayerAttentionFusion is renamed from the legacy
  uncited "AdapterFusion" to be honest about what it is).
- Real debiased CKA via the unbiased HSIC₁ estimator
  (Song et al. 2012, Kornblith et al. 2019), not the diagonal-zeroed Gram
  hack the original notebook called "unbiased."
- A `verify-no-simulation` Makefile target that greps for the legacy
  `FAST_DRY_RUN` pattern and refuses to pass if any survives — a regression
  guard against the original failure mode.
- An `aggregate.py` that rejects run.json files missing provenance fields
  (`git_sha`, `config_hash`, `wall_clock_seconds`). You can't hand-edit a
  number into the report.

## Status

**Project paused.** The pre-registered decision criteria failed; the original
plan said *"if any criterion fails, do not spend more compute hoping the next
batch will fix it."* No more compute was spent. The repository is preserved as
an honest record of what was tried and what was found.
