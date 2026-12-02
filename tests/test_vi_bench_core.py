r"""Momentum weights and the batched linear algebra.

Theory links: the weight identities are those of the paper's proof of the stochastic guarantee
(``t_{k+1}(t_{k+1}-1) = (1 - q t_{k+1}) t_k^2`` and ``1 <= t_{k+1} <= min{k+1, q^{-1/2}}``); the
prox and JKO maps are checked through their optimality conditions.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import sqrtm

from vi_bench import linalg as LA
from vi_bench import weights as W

QS = [0.0, 1e-6, 1e-4, 1e-2, 0.1, 0.5]


# ---------------------------------------------------------------- weights
@pytest.mark.parametrize("q", QS)
def test_weight_recursion_identity(q):
    t, beta = W.cp_weights(q, 3000)
    lhs = t[1:] * (t[1:] - 1.0)
    rhs = (1.0 - q * t[1:]) * t[:-1] ** 2
    assert np.allclose(lhs, rhs, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("q", QS)
def test_weight_bounds(q):
    K = 3000
    t, _ = W.cp_weights(q, K)
    k = np.arange(K)
    assert t[0] == 0.0 and t[1] == 1.0
    assert np.all(t[1:] >= 1.0 - 1e-15)
    assert np.all(t[1:] <= k + 1 + 1e-12)
    if q > 0:
        assert np.all(t[1:] <= q ** -0.5 * (1 + 1e-12))


def test_q0_is_beck_teboulle():
    t, beta = W.cp_weights(0.0, 500)
    tb, bb = W.bt_weights(500)
    assert np.array_equal(t, tb)
    assert np.allclose(beta, bb, rtol=0, atol=1e-15)
    assert beta[0] == -1.0 and beta[1] == 0.0          # first two steps are plain prox-grad


@pytest.mark.parametrize("q", [1e-4, 1e-2, 0.1])
def test_beta_limit(q):
    _, beta = W.cp_weights(q, 200_000 if q < 1e-3 else 20_000)
    lim = (1 - math.sqrt(q)) / (1 + math.sqrt(q))
    assert abs(beta[-1] - lim) < 1e-10


def test_vectorized_weights_match_scalar():
    qs = np.array(QS)
    t, beta = W.cp_weights(qs, 400)
    for j, q in enumerate(QS):
        ts, bs = W.cp_weights(q, 400)
        assert np.array_equal(t[:, j], ts) and np.array_equal(beta[:, j], bs)


def test_weights_reject_bad_q():
    with pytest.raises(ValueError):
        W.cp_weights(1.0, 3)
    with pytest.raises(ValueError):
        W.cp_weights(-0.1, 3)


# ---------------------------------------------------------------- prox / JKO
def _rand_sym(rng, R, d, scale=1.0):
    G = rng.normal(size=(R, d, d)) * scale
    return 0.5 * (G + np.swapaxes(G, 1, 2))


def test_entropy_prox_optimality():
    rng = np.random.default_rng(1)
    R, d = 64, 7
    AZ = rng.normal(size=(R, d, d)) * 2.0                 # not symmetric on purpose
    h = rng.uniform(1e-4, 2.0, size=R)
    Ap, a = LA.entropy_prox(AZ, h)
    assert np.all(a > 0)
    #  stationarity on symmetric matrices: A_+ - h A_+^{-1} = sym(A_Z)
    res = Ap - h[:, None, None] * np.linalg.inv(Ap) - LA.sym(AZ)
    assert np.abs(res).max() < 1e-11


def test_entropy_prox_no_cancellation_for_negative_eigenvalues():
    e = np.array([[-1e4, -1.0, 0.0, 3.0]])
    h = 1e-6
    _, a = LA.entropy_prox(np.diag(e[0])[None], h)
    ee = e[0]
    exact = np.sort(np.where(ee < 0, 2 * h / (np.sqrt(ee ** 2 + 4 * h) - ee),
                             0.5 * (ee + np.sqrt(ee ** 2 + 4 * h))))
    assert np.allclose(np.sort(a[0]), exact, rtol=1e-14, atol=0)


def test_jko_optimality():
    rng = np.random.default_rng(2)
    R, d = 64, 6
    B = rng.normal(size=(R, d, d))
    S_half = B @ np.swapaxes(B, 1, 2)
    h = rng.uniform(1e-4, 2.0, size=R)
    A_plus, r = LA.jko_entropy(S_half, h)
    lam = np.linalg.eigvalsh(S_half)
    #  sqrt(l_+) - h / sqrt(l_+) = sqrt(l), eigenvalue by eigenvalue (both sorted)
    rr = np.sort(r, axis=1)
    assert np.abs(rr - h[:, None] / rr - np.sqrt(np.clip(lam, 0, None))).max() < 1e-11
    #  matrix form of Diao et al. eq. (21)
    for k in range(0, R, 13):
        S = S_half[k]
        hk = h[k]
        Sp = 0.5 * (S + 2 * hk * np.eye(d) + np.real(sqrtm(S @ (S + 4 * hk * np.eye(d)))))
        assert np.abs(A_plus[k] @ A_plus[k] - Sp).max() < 1e-9 * max(1.0, np.abs(Sp).max())


# ---------------------------------------------------------------- accurate formulas
def test_xm_log1p():
    x = np.array([-0.5, -0.0999, -1e-3, -1e-7, 0.0, 1e-12, 1e-5, 1.9e-3, 2.1e-3, 0.0999,
                  0.1001, 0.3, 5.0])
    ref = np.array([float(_mp_xm_log1p(v)) for v in x])
    got = LA.xm_log1p(x)
    nz = ref != 0
    assert np.all(np.abs(got[nz] - ref[nz]) <= 1e-14 * np.abs(ref[nz]))
    assert got[~nz].tolist() == [0.0] * int((~nz).sum())


def _mp_xm_log1p(v):
    import decimal
    decimal.getcontext().prec = 60
    x = decimal.Decimal(v)
    return x - (1 + x).ln()


def test_bures_matches_naive_and_is_accurate_near_zero():
    rng = np.random.default_rng(3)
    R, d = 32, 5
    G1 = rng.normal(size=(R, d, d))
    G2 = rng.normal(size=(R, d, d))
    S1 = G1 @ np.swapaxes(G1, 1, 2) + 0.1 * np.eye(d)
    S2 = G2 @ np.swapaxes(G2, 1, 2) + 0.1 * np.eye(d)
    A1, A2 = LA.sqrtm_psd(S1), LA.sqrtm_psd(S2)
    got = LA.bures_sq(A1, A2)
    ref = LA.bures_sq_naive(S1, S2)
    assert np.allclose(got, ref, rtol=1e-9, atol=1e-12)
    #  near zero: A1 = A2 + eps * E, E symmetric; B^2 = eps^2 ||E||_F^2 when A2 commutes
    #  with E, and is O(eps^2) in general -- the naive formula floors at ~1e-15
    eps = 1e-9
    E = _rand_sym(rng, R, d)
    A2d = np.broadcast_to(np.diag(np.linspace(0.5, 2.0, d)), (R, d, d)).copy()
    Ed = np.zeros_like(E)
    idx = np.arange(d)
    Ed[:, idx, idx] = E[:, idx, idx]                            # diagonal => commutes
    got = LA.bures_sq(A2d + eps * Ed, A2d)
    exact = eps ** 2 * (Ed ** 2).sum(axis=(1, 2))
    assert np.allclose(got, exact, rtol=1e-6)


def test_logdet_ratio_term():
    rng = np.random.default_rng(4)
    N = _rand_sym(rng, 10, 4, scale=0.1)
    S = np.eye(4) + N
    ref = np.trace(S, axis1=1, axis2=2) - 4 - np.linalg.slogdet(S)[1]
    assert np.allclose(LA.logdet_ratio_term(N), ref, rtol=1e-10)


def test_finite_rows():
    x = np.ones((4, 3))
    x[1, 0] = np.nan
    x[2, 2] = np.inf
    x[3, 1] = 1e9
    assert LA.finite_rows(x, cap=1e8).tolist() == [True, False, False, False]


def test_jko_factor_form_equals_eigen_form_and_is_accurate_when_singular():
    rng = np.random.default_rng(5)
    R, d = 40, 6
    B = rng.normal(size=(R, d, d))
    h = rng.uniform(1e-3, 1.0, size=R)
    A1, r1 = LA.jko_entropy_factor(B, h)
    A2, r2 = LA.jko_entropy(B @ np.swapaxes(B, 1, 2), h)
    assert np.abs(A1 - A2).max() < 1e-10
    #  singular B: the exact JKO image of the zero eigenvalue is h, i.e. sqrt(l_+) = sqrt(h)
    Bs = np.diag([0.0, 1.0, 2.0])[None]
    _, r = LA.jko_entropy_factor(Bs, 0.25)
    want = [0.5, 0.5 * (1 + np.sqrt(2)), 0.5 * (2 + np.sqrt(5))]
    assert np.allclose(np.sort(r[0]), np.sort(want), rtol=1e-15)
