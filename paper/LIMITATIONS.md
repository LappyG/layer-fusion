# Limitations

> **Phase 1 placeholder.** This file will be finalized in Phase 4 once experimental
> results land. Tracked here so the paper draft has a section to fill in.

The Parallel Residual Highway Tensor Fusion study is bounded by the following:

- **Datasets:** GLUE only (SST-2, MRPC, QNLI, RTE, MNLI-m, MNLI-mm). No SuperGLUE,
  no MMLU, no non-English benchmarks. Claims of generality beyond English encoder
  classification should be tempered.
- **Backbones:** RoBERTa-base and RoBERTa-large. Behavior on other encoder families
  (e.g. DeBERTa, ELECTRA) or decoder-only models is not evaluated.
- **Theoretical status:** The "representational collapse via gradient concentration"
  argument is presented as a **conjecture** with empirical validation, not a formal
  theorem. The connection between spherical-normalization, gradient magnitude, and
  CKA threshold is supported by measurement, not proof.
- **Baselines:**
  - LayerDrop (Fan et al. 2020) is reimplemented from the paper description; we
    do not use the original fairseq code.
  - AdapterFusion (Pfeiffer et al. 2021) is **not** used directly. The corresponding
    baseline is renamed `LayerAttentionFusion` and is a simplified attention-over-
    layer-bottlenecks scheme, not the full pretrained-adapter fusion from the paper.
- **Compute:** Reported numbers are 5-seed averages on A100. We do not exhaustively
  sweep optimizer hyperparameters beyond the documented grid.
- **Statistical claims:** Paired bootstrap with Holm correction across baselines.
  Effect sizes are reported alongside p-values; we discourage reading isolated p-values.
