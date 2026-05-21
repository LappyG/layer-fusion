"""Debiased linear CKA via the HSIC₁ unbiased estimator.

CRITICAL: replaces the legacy "diagonal-zeroed Gram" trick at
`archive/legacy/scripts/build_great_one_notebook.py:737`, which called itself
"unbiased CKA" without implementing the actual unbiased estimator. That code
just zeroed the diagonals of K and L and divided by sqrt of their Frobenius
norms — biased, but presented as unbiased.

This module implements the canonical unbiased CKA used in the literature:

    HSIC₁(K, L) = 1/(n(n-3)) · [ tr(K̃ L̃)
                                + (1ᵀK̃1)(1ᵀL̃1) / ((n-1)(n-2))
                                − 2/(n-2) · 1ᵀK̃L̃1 ]
    CKA(K, L)   = HSIC₁(K, L) / √(HSIC₁(K, K) · HSIC₁(L, L))

where K̃, L̃ are K, L with the diagonal zeroed and K, L are linear-kernel
Gram matrices K = XXᵀ, L = YYᵀ.

References:
- Song et al. 2012, "Feature Selection via Dependence Maximization", Eq. 5
  (the unbiased HSIC₁ estimator).
- Kornblith et al. 2019, "Similarity of Neural Network Representations
  Revisited", Appendix A (debiased CKA formulation used here).

Requires n ≥ 4 (the estimator has a (n-3) denominator). `tests/test_cka.py`
checks: CKA(X, X) ≈ 1; permutation invariance; agreement with a hand-rolled
reference to 1e-5 on random Gaussian data.
"""

from __future__ import annotations

import torch


def _gram_centered(K: torch.Tensor) -> torch.Tensor:
    """Return K with diagonal zeroed (K̃ in the HSIC₁ formula)."""
    diag = torch.diagonal(K)
    return K - torch.diag(diag)


def hsic1(K: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Unbiased HSIC₁ estimator on two square Gram matrices K, L (n × n).

    K and L should NOT be pre-centered — this function zeroes diagonals
    internally per Song et al. 2012 Eq. 5.
    """
    if K.dim() != 2 or K.size(0) != K.size(1):
        raise ValueError(f"K must be square; got shape {tuple(K.shape)}")
    if L.shape != K.shape:
        raise ValueError(f"K and L shapes differ: {tuple(K.shape)} vs {tuple(L.shape)}")
    n = K.size(0)
    if n < 4:
        raise ValueError(f"HSIC₁ requires n >= 4; got n={n}")

    K = K.to(torch.float64)
    L = L.to(torch.float64)
    K_t = _gram_centered(K)
    L_t = _gram_centered(L)

    ones = K_t.new_ones(n)
    trace_term = (K_t * L_t).sum()
    ones_term = (ones @ K_t @ ones) * (ones @ L_t @ ones) / ((n - 1) * (n - 2))
    cross_term = (2.0 / (n - 2)) * (ones @ K_t @ L_t @ ones)
    return (trace_term + ones_term - cross_term) / (n * (n - 3))


def debiased_linear_cka(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Debiased linear CKA between two feature matrices.

    X: (n, d_x), Y: (n, d_y). Returns a scalar tensor in [0, 1].
    """
    if X.size(0) != Y.size(0):
        raise ValueError(f"X and Y must have same n; got {X.size(0)} vs {Y.size(0)}")
    n = X.size(0)
    if n < 4:
        raise ValueError(f"Debiased CKA requires n >= 4; got n={n}")

    X = X.to(torch.float64)
    Y = Y.to(torch.float64)
    K = X @ X.T
    L = Y @ Y.T

    hsic_kl = hsic1(K, L)
    hsic_kk = hsic1(K, K)
    hsic_ll = hsic1(L, L)
    cka = hsic_kl / (torch.sqrt(hsic_kk * hsic_ll) + 1e-12)
    # Numerical clipping — the unbiased estimator can return slightly negative
    # values on finite samples; clamp to [0, 1] for downstream display only.
    return cka.clamp(min=0.0, max=1.0).to(torch.float32)


def cka_matrix(features: list[torch.Tensor]) -> torch.Tensor:
    """Pairwise debiased CKA between a list of feature tensors.

    features: list of (n, d_i) tensors, same n across the list.
    Returns: (len(features), len(features)) symmetric matrix.
    """
    k = len(features)
    out = torch.zeros(k, k)
    for i in range(k):
        for j in range(i, k):
            v = debiased_linear_cka(features[i], features[j])
            out[i, j] = v
            out[j, i] = v
    return out
