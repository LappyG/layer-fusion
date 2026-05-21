# Limitations

This document lists the caveats that any reader of the paper should know. The
list is meant to be inspected directly by reviewers and embedded into the
paper's Discussion section before submission.

## Scope

- **Datasets.** Five GLUE classification tasks (SST-2, MRPC, QNLI, RTE, MNLI
  matched + mismatched). No SuperGLUE, no MMLU, no QA, no generation, no
  non-English benchmarks. Generalization claims must stop at "English encoder
  classification on GLUE-style natural-language inference / sentiment / paraphrase."
- **Backbones.** RoBERTa-base and RoBERTa-large only. We make no claim about
  DeBERTa, ELECTRA, or any decoder-only model. The collapse mechanism we
  conjecture in `theoretical_motivation.tex` could plausibly transfer to those
  families, but we do not measure it.
- **Picked layers.** We fuse exactly the L/3, 2L/3, L hidden states. The
  choice is consistent with prior work on layer probing
  ([Tenney et al. 2019](https://aclanthology.org/P19-1452/),
  [Peters et al. 2018](https://aclanthology.org/N18-1202/)) and matches the
  legacy configuration, but is not exhaustively optimized.

## Theoretical claims

- **The collapse argument is a conjecture, not a theorem.** The mechanism
  described in Section "Theoretical Motivation" is an informal account of why
  multiplicative fusion is at risk of representational collapse. We do not
  derive a closed-form rate, do not bound the post-training distribution of the
  CP projections under realistic optimizers, and do not prove that
  representation alignment is the unique escape route from the small-gradient
  regime. Calling this a proof, as the legacy draft of this work did, would be
  an overclaim.
- **Connection to existing rank-collapse results is by analogy.** We cite Dong
  et al. 2021 and Noci et al. 2022 because their mechanisms (rank collapse in
  stacked pure attention, signal propagation in transformers) share the
  high-level pattern of representation degeneracy from a missing
  alignment-independent gradient path. The mechanisms themselves are distinct;
  we do not extend their proofs.

## Baselines

- **LayerDrop** is reimplemented from the paper description
  ([Fan et al. 2020](https://arxiv.org/abs/1909.11556)); we do not run the
  fairseq reference implementation. We verify the drop-rate behavior in
  `tests/test_layerdrop.py` but cannot rule out subtle deviations from the
  original setup.
- **AdapterFusion is not used.** The baseline in this paper labeled
  `LayerAttentionFusion` is a single-task variant that combines three jointly
  trained adapter streams via single-head attention. This is **not** the
  cross-task adapter composition of
  [Pfeiffer et al. 2021](https://aclanthology.org/2021.eacl-main.39/). The
  baseline was misattributed as "AdapterFusion" in the legacy draft; renaming
  it here is part of the honesty fix.
- **ScaLearn** is implemented as a simplified single-task version of
  [Tian et al. 2024](https://openreview.net/forum?id=scalearn) (verify
  citation in `references.bib`). The original work targets multi-task transfer;
  we restrict to one task per run. The frozen-backbone variant matches the
  spirit of the original; the unfrozen variant we include as an explicit parity
  baseline is not Tian et al.'s contribution.

## Compute and HP search

- Mean ± std reported over five seeds per (model, dataset, backbone) cell.
  Five seeds is enough to detect medium-effect-size differences with
  paired-bootstrap testing but not enough to make fine claims about variance
  itself.
- Learning-rate search restricted to `{1e-5, 2e-5, 3e-5} × {16, 32}` on seed 0
  only; the winning combination is frozen for the other four seeds. Wider
  searches (cosine schedules, longer warmup, larger batch) may shift absolute
  numbers but are unlikely to change the relative comparisons that drive the
  paper's conclusions.

## Statistical claims

- Paired bootstrap with 10,000 resamples on the per-example dev predictions
  from seed 0, with Holm--Bonferroni correction across the seven
  baseline-vs-ours comparisons within each (dataset, backbone) cell.
  We report `p`-values and effect sizes together; readers should not interpret
  isolated `p < 0.05` as a strong claim, especially on small-dev-set tasks
  like RTE.

## Reproducibility

- Every result has a corresponding `results/<git_sha>/<config_hash>/run.json`
  file. The aggregation script (`experiments/aggregate.py`) refuses to ingest
  any JSON missing the provenance fields. Tampered or hand-written records
  cannot be silently aggregated.
- All training and evaluation code is in this repository; no proprietary
  data or models are used.
