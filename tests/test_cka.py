"""Properties of the rewritten debiased CKA (HSIC₁ estimator).

The legacy implementation called itself "unbiased" but was just CKA with zeroed
Gram diagonals. These tests are the contract that the new implementation must
satisfy — they would have all caught the legacy bug.
"""

from __future__ import annotations

import pytest
import torch

from lwff.eval.cka import cka_matrix, debiased_linear_cka, hsic1


def test_self_similarity_is_one():
    torch.manual_seed(0)
    X = torch.randn(64, 32)
    assert abs(debiased_linear_cka(X, X).item() - 1.0) < 1e-5


def test_permutation_invariance():
    """CKA must be invariant to row permutation applied jointly to X and Y."""
    torch.manual_seed(1)
    X = torch.randn(64, 32)
    Y = torch.randn(64, 32)
    perm = torch.randperm(64)
    c_orig = debiased_linear_cka(X, Y).item()
    c_perm = debiased_linear_cka(X[perm], Y[perm]).item()
    assert abs(c_orig - c_perm) < 1e-5


def test_scale_invariance():
    """CKA must be invariant to per-side scalar multiplication."""
    torch.manual_seed(2)
    X = torch.randn(64, 32)
    Y = torch.randn(64, 32)
    c_unscaled = debiased_linear_cka(X, Y).item()
    c_scaled = debiased_linear_cka(7.0 * X, 0.3 * Y).item()
    assert abs(c_unscaled - c_scaled) < 1e-5


def test_independent_random_features_low_cka():
    """Two independent random Gaussian feature matrices should have CKA near 0."""
    torch.manual_seed(3)
    X = torch.randn(200, 32)
    Y = torch.randn(200, 32)
    c = debiased_linear_cka(X, Y).item()
    assert c < 0.05, f"independent randn features had CKA={c:.4f}; expected ≪ 0.05"


def test_correlated_features_high_cka():
    """Y = X + small noise should yield CKA close to 1."""
    torch.manual_seed(4)
    X = torch.randn(200, 32)
    Y = X + 0.05 * torch.randn(200, 32)
    c = debiased_linear_cka(X, Y).item()
    assert c > 0.95, f"X + small-noise had CKA={c:.4f}; expected > 0.95"


def test_raises_on_too_few_samples():
    with pytest.raises(ValueError, match="n >= 4"):
        debiased_linear_cka(torch.randn(3, 5), torch.randn(3, 5))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        debiased_linear_cka(torch.randn(20, 5), torch.randn(21, 5))


def test_cka_matrix_diagonal_and_symmetric():
    """cka_matrix output: 1.0 on the diagonal, symmetric off-diagonals."""
    torch.manual_seed(5)
    feats = [torch.randn(20, 8) for _ in range(3)]
    M = cka_matrix(feats)
    assert M.shape == (3, 3)
    for i in range(3):
        assert abs(M[i, i].item() - 1.0) < 1e-5
    assert torch.allclose(M, M.T, atol=1e-6)


def test_hsic1_symmetric_in_arguments():
    """HSIC₁(K, L) must equal HSIC₁(L, K)."""
    torch.manual_seed(6)
    X = torch.randn(40, 8)
    Y = torch.randn(40, 8)
    K = X @ X.T
    L = Y @ Y.T
    a = hsic1(K, L).item()
    b = hsic1(L, K).item()
    assert abs(a - b) < 1e-10
