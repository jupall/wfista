r"""The two problems and their oracles.

Theory link: the paper's stochastic oracle for the Hessian Monte Carlo oracle, with the
single-sample constant of its BW oracle divided by the batch size (variance
``<= sigma^2 zeta(T)^2``, ``sigma^2 = 2 L^2 / m``, ``zeta(T) = ||A||_F``), is *measured* here on
random states (unbiasedness and the mean-squared-error bound in the lift norm).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from scipy.special import expit

from vi_bench import linalg as LA
from vi_bench import problems as PR


@pytest.fixture(scope="module")
def quad():
    return PR.QuadraticProblem()


@pytest.fixture(scope="module")
def logi():
    return PR.LogisticProblem()


def _rand_states(rng, P, R, spread=0.5):
    b = P.b_star + spread * rng.normal(size=(R, P.d)) * math.sqrt(P.facts()["lmax_Sigma_star"])
    G = rng.normal(size=(R, P.d, P.d)) * spread
    A = LA.sym(P.A_star + G)
    #  make A positive definite (the iterates are): shift the spectrum
    w, U = np.linalg.eigh(A)
    A = LA.from_eig(U, np.abs(w) + 0.05)
    return b, A


# =================================================================== quadratic
def test_quadratic_constants_exact(quad):
    ev = np.linalg.eigvalsh(quad.Q)
    assert math.isclose(quad.L, ev.max(), rel_tol=1e-12)
    assert math.isclose(quad.alpha, ev.min(), rel_tol=1e-12)
    assert np.abs(quad.A_star @ quad.Q @ quad.A_star - np.eye(quad.d)).max() < 1e-12
    b, A = quad.b_star[None], quad.A_star[None]
    assert abs(quad.free_energy(b, A)[0] - quad.F_star) < 1e-12
    assert quad.gap(b, A)[0] == pytest.approx(0.0, abs=1e-28)


def test_quadratic_gap_is_kl(quad):
    rng = np.random.default_rng(0)
    b, A = _rand_states(rng, quad, 50, spread=0.3)
    S = A @ A
    z = b - quad.c
    QS = quad.Q @ S
    kl = 0.5 * (np.trace(QS, axis1=1, axis2=2) - quad.d - np.linalg.slogdet(QS)[1]
                + np.einsum("ri,ij,rj->r", z, quad.Q, z))
    assert np.allclose(quad.gap(b, A), kl, rtol=1e-10)
    assert np.allclose(quad.gap(b, A), quad.free_energy(b, A) - quad.F_star, rtol=1e-9)
    assert np.allclose(quad.w2sq(b, A),
                       (z * z).sum(1) + LA.bures_sq_naive(S, quad.Sigma_star), rtol=1e-9)


def test_quadratic_mc_oracle_sufficient_statistic(quad):
    rng = np.random.default_rng(1)
    b, A = _rand_states(rng, quad, 6)
    X = rng.normal(size=(6, 37, quad.d))
    p1, M1 = quad.oracle_from_samples(b, A, X)
    p2, M2 = quad.oracle_mc(b, A, X.mean(1))
    assert np.abs(p1 - p2).max() < 1e-12 and np.abs(M1 - M2).max() < 1e-12
    pe, Me = quad.oracle_exact(b, A)
    assert np.abs(M1 - Me).max() < 1e-13


@pytest.mark.parametrize("m", [1, 7, 100])
def test_quadratic_assumption_O(quad, m):
    r"""Unbiasedness and ``E||g_hat - g||^2 = tr(A Q^2 A)/m <= L^2 ||A||_F^2 / m
    <= 2 L^2 ||A||_F^2 / m`` (``sharp`` and ``manuscript`` constants)."""
    rng = np.random.default_rng(2)
    b, A = _rand_states(rng, quad, 4)
    gen = np.random.default_rng(3)
    n = 20000
    errs = np.empty((n, 4))
    pe, _ = quad.oracle_exact(b, A)
    sums = np.zeros_like(pe)
    for i in range(n):
        xb = np.stack([quad.draw(gen, m) for _ in range(4)])
        p, _ = quad.oracle_mc(b, A, xb)
        sums += p
        errs[i] = ((p - pe) ** 2).sum(1)
    exact_mse = np.einsum("rij,jk,rki->r", A, quad.Q @ quad.Q, A) / m
    mean = errs.mean(0)
    se = errs.std(0) / math.sqrt(n)
    assert np.all(np.abs(mean - exact_mse) < 5 * se)
    zeta2 = (A * A).sum(axis=(1, 2))
    assert np.all(exact_mse <= quad.L ** 2 * zeta2 / m)              # sharp constant
    assert np.all(exact_mse <= 2 * quad.L ** 2 * zeta2 / m)          # the paper's constant
    bias = sums / n - pe
    assert np.all(np.abs(bias) < 5 * np.sqrt(exact_mse[:, None] / n))


# ------------------------------------------------- the paper's normalization (fixed_L)
def test_fixed_L_normalization():
    k = 1e4
    P = PR.QuadraticProblem(kappa=k, center=0.3, normalization="fixed_L")
    f = P.facts()
    assert P.L == pytest.approx(1.0) and P.alpha == pytest.approx(1.0 / k)
    assert f["lmin_Sigma_star"] == pytest.approx(1.0)
    assert f["lmax_Sigma_star"] == pytest.approx(k)
    assert f["normalization"] == "fixed_L" and f["kappa"] == pytest.approx(k)
    #  the class default stays unit_alpha: stored configurations rebuild their problem
    assert PR.QuadraticProblem().normalization == "unit_alpha"
    assert PR.make_problem("quadratic", kappa=30.0, center=0.5).L == pytest.approx(30.0)
    assert PR.make_problem("quadratic", kappa=k, normalization="fixed_L").L == pytest.approx(1.0)
    with pytest.raises(ValueError):
        PR.QuadraticProblem(normalization="fixed_alpha")


def test_fixed_L_is_unit_alpha_rescaled():
    r"""``x -> sqrt(kappa) x`` maps ``unit_alpha`` with ``(center, init_scale) / sqrt(kappa)``
    onto ``fixed_L`` with ``(center, init_scale)``, and both methods are equivariant at fixed
    ``h L``: same runs (exact and Monte Carlo oracle), same exact expectations, same theory steps
    and gap bounds."""
    from vi_bench import algorithms as ALG
    from vi_bench import exact_quadratic as EQ
    from vi_bench import protocol as PC
    from vi_bench import theory as TH

    k = 1e3
    F = PR.QuadraticProblem(kappa=k, center=0.3, init_scale=1.0, normalization="fixed_L")
    U = PR.QuadraticProblem(kappa=k, center=0.3 / math.sqrt(k), init_scale=1.0 / math.sqrt(k))
    assert F.gap(*F.init_state(1))[0] == pytest.approx(U.gap(*U.init_state(1))[0], rel=1e-9)
    assert F.w2sq(*F.init_state(1))[0] == pytest.approx(k * U.w2sq(*U.init_state(1))[0],
                                                        rel=1e-9)
    gam = np.array([1.0, 0.1, 1e-3])
    for method in ("bw-fista", "fb-gvi"):
        rf = ALG.run(F, method, gam / F.L, 200, track_k=[50, 200])
        ru = ALG.run(U, method, gam / U.L, 200, track_k=[50, 200])
        np.testing.assert_allclose(rf.track_gap, ru.track_gap, rtol=1e-8)
        gens = lambda: [np.random.default_rng(11 + i) for i in range(2)]      # noqa: E731
        kw = dict(oracle="stoch", m=10, seed_index=np.tile([0, 1], 3), track_k=[150])
        sf = ALG.run(F, method, np.repeat(gam / F.L, 2), 150, gens=gens(), **kw)
        su = ALG.run(U, method, np.repeat(gam / U.L, 2), 150, gens=gens(), **kw)
        np.testing.assert_allclose(sf.track_gap, su.track_gap, rtol=1e-8)
        ef = EQ.expected(F, method, gam / F.L, 150, 10)["gap"]
        eu = EQ.expected(U, method, gam / U.L, 150, 10)["gap"]
        np.testing.assert_allclose(ef, eu, rtol=1e-9)
    ff, fu = F.facts(), U.facts()
    for m in (None, 1, 100):
        cf, cu = TH.make_consts(ff, m, "manuscript"), TH.make_consts(fu, m, "manuscript")
        for method in ("bw-fista", "fb-gvi"):
            for K in (10, 1000, 100000):
                sf = PC.theory_step_for(method, cf, K)
                su = PC.theory_step_for(method, cu, K)
                assert sf.h * F.L == pytest.approx(su.h * U.L, rel=1e-6)
                #  W2^2 scales with the map; gap bounds do not
                scale = k if sf.metric == "w2sq" else 1.0
                assert sf.bound == pytest.approx(scale * su.bound, rel=1e-6)


# =================================================================== logistic
def _their_data(seed, D=10, N_DATA=20):
    #  Diao et al.'s data generation, written out independently of problems.diao_logistic_data
    rng = np.random.default_rng(seed)
    sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))
    theta_true = rng.multivariate_normal(np.zeros(D), np.eye(D))
    X = rng.multivariate_normal(np.zeros(D), np.eye(D), size=N_DATA)
    X = X / np.sqrt(np.linalg.eigvalsh(X.T @ X).max())          # so lambda_max(X'X) = 1
    Y = (rng.random(N_DATA) < sigmoid(X @ theta_true)).astype(float)
    return X, Y


def test_logistic_data_is_diaos(logi):
    X, Y = _their_data(0)
    assert np.array_equal(X, logi.X) and np.array_equal(Y, logi.Y)
    assert logi.data_seed == 0 and logi.rejected_seeds == []
    assert logi.cert.gordan_value > 1e-2
    assert logi.L == pytest.approx(0.25, rel=1e-12)
    assert logi.alpha == 0.0


def test_logistic_potential_matches_diao_formulas(logi):
    X, Y = logi.X, logi.Y
    V_them = lambda th: np.log(1 + np.exp(X @ th)).sum() - Y @ (X @ th)
    g_them = lambda th: -(Y - expit(X @ th)) @ X
    H_them = lambda th: X.T @ np.diag(expit(X @ th) / (1 + np.exp(X @ th))) @ X
    rng = np.random.default_rng(0)
    for _ in range(5):
        th = rng.normal(size=logi.d) * 3
        assert logi.value(th) == pytest.approx(V_them(th), rel=1e-12)
        assert np.abs(logi.grad(th) - g_them(th)).max() < 1e-12
        assert np.abs(logi.hess(th) - H_them(th)).max() < 1e-12


def test_separability_certificates():
    rng = np.random.default_rng(0)
    d = 3
    #  separable: every phi_i has a positive first coordinate
    Phi = rng.normal(size=(12, d))
    Phi[:, 0] = np.abs(Phi[:, 0]) + 0.1
    assert PR.separability_certificate(Phi).separable
    #  not separable: +-e_j for every j, plus noise rows
    Phi = np.vstack([np.eye(d), -np.eye(d), rng.normal(size=(4, d))])
    cert = PR.separability_certificate(Phi)
    assert not cert.separable and cert.gordan_value > 0 and cert.recession_value <= 1e-9
    #  rank deficient: no minimizer either (flat direction)
    Phi = np.vstack([np.eye(d)[:2], -np.eye(d)[:2]])
    assert PR.separability_certificate(Phi).separable


def test_seed_screening():
    #  seeds 2, 4, 5, 6 of the Diao instance are separable; 3 is non-separable but its Gordan
    #  margin is 7e-5 (nearly separable, lambda_max(Sigma*) ~ 6e5); 7 is the first admissible
    P = PR.LogisticProblem(data_seed=2)
    assert P.data_seed == 7 and P.rejected_seeds == [2, 3, 4, 5, 6]
    assert "margin" in dict(P.rejected)[3] and "separable" in dict(P.rejected)[2]
    assert P.res_mean < 1e-12 and P.res_cov < 1e-12
    with pytest.raises(ValueError):
        PR.LogisticProblem(data_seed=2, screen=False)
    X, Y, _ = PR.diao_logistic_data(3)
    cert = PR.separability_certificate((2 * Y - 1)[:, None] * X)
    assert not cert.separable and 0 < cert.gordan_value < 1e-3


def test_logistic_quadrature_is_converged(logi):
    rng = np.random.default_rng(2)
    b, A = _rand_states(rng, logi, 5, spread=0.3)
    audit = logi.quadrature_audit(b, A)
    assert audit["dF"] < 1e-11 and audit["dp"] < 1e-12 and audit["dM"] < 1e-12


def test_logistic_quadrature_chunking_is_bitwise_neutral(logi):
    P = copy.deepcopy(logi)
    rng = np.random.default_rng(11)
    b, A = _rand_states(rng, P, 40, spread=0.3)
    A[3] *= 8.0                                  # a wide row: refines the rule
    b[5] = P.b_star                              # and a row next to the optimum
    A[5] = P.A_star + 1e-9 * LA.sym(rng.normal(size=(P.d, P.d)))
    ref = P.gap(b, A)
    eref = P._expect(b, A)
    assert P.quad_stats()["quad_refits"] == 1 and not P.quad_stats()["quad_capped"]
    for chunk in (1, 3, 7, 1000):
        assert np.array_equal(P.gap(b, A, chunk=chunk), ref)
        assert all(np.array_equal(x, y) for x, y in zip(P._expect(b, A, chunk=chunk), eref))
    #  a smaller memory budget only shortens the passes
    P.QUAD_BUDGET = 3 * P.n * P.qz.size
    assert P._rows_per_pass(256) == 3
    assert np.array_equal(P.gap(b, A), ref)


def test_logistic_quadrature_memory_is_bounded(logi):
    """The crash of the first logistic_stoch_full run: one BW-FISTA run (m = 1) ended with a
    marginal sd of 6.4e4, and the refined rule asked for 295 GiB per temporary."""
    import tracemalloc
    P = copy.deepcopy(logi)
    P.QUAD_BUDGET = 2 ** 16
    P.quad_panels_max = P.QUAD_BUDGET // (P.n * P.quad_order)         # 204 panels, reach 34
    P.reset_quadrature()
    rng = np.random.default_rng(12)
    b, A = _rand_states(rng, P, 6, spread=0.3)
    A[2] = P.A_star * 2e4                        # sd ~ 6e4: 4.5e5 panels without the cap
    tracemalloc.start()
    g = P.gap(b, A)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    st = P.quad_stats()
    assert st["quad_panels"] == P.quad_panels_max and st["quad_capped"]
    assert st["quad_max_sd"] > 5e4
    assert np.all(np.isfinite(g)) and g[2] > 1e4
    assert peak < 32 * 8 * P.QUAD_BUDGET         # a few temporaries of at most QUAD_BUDGET


@pytest.mark.parametrize("beyond", [10.0, 100.0])
def test_logistic_rule_beyond_its_reach_degrades_gracefully(logi, beyond):
    """What the cap costs: a rule used ``beyond`` times past its reach (panels / 6)."""
    P = copy.deepcopy(logi)
    rng = np.random.default_rng(13)
    A = (P.A_star * (beyond * P.quad_panels0 / 6.0) / P.sd_star.max())[None]
    b = (P.b_star + 0.3 * rng.normal(size=P.d))[None]
    P.quad_panels_max = P.quad_panels0
    P.reset_quadrature()
    g = P.gap(b, A)[0]
    assert P.quad_stats()["quad_capped"]
    P.quad_panels_max = 10 ** 6
    P.reset_quadrature()
    ref = P.gap(b, A)[0]                         # refined to 7.5 sd panels
    assert not P.quad_stats()["quad_capped"]
    assert abs(g - ref) <= 1e-6 * ref


def test_logistic_exact_oracle_vs_monte_carlo(logi):
    rng = np.random.default_rng(3)
    b, A = _rand_states(rng, logi, 2, spread=0.2)
    pe, Me = logi.oracle_exact(b, A)
    X = rng.normal(size=(2, 200_000, logi.d))
    Y = b[:, None, :] + X @ np.swapaxes(A, 1, 2)
    g = logi.grad(Y)
    z = (g.mean(1) - pe) / (g.std(1) / math.sqrt(X.shape[1]))
    assert np.abs(z).max() < 5


def test_logistic_optimum_certified(logi):
    assert logi.res_mean < 1e-12 and logi.res_cov < 1e-12


def test_logistic_gap_accuracy(logi):
    rng = np.random.default_rng(4)
    b, A = _rand_states(rng, logi, 20, spread=0.3)
    g = logi.gap(b, A)
    naive = logi.free_energy(b, A) - logi.F_star
    assert np.allclose(g, naive, rtol=1e-9, atol=1e-12)
    #  second-order behaviour down to tiny deviations: gap(t)/t^2 converges
    db = rng.normal(size=logi.d)
    E = LA.sym(rng.normal(size=(logi.d, logi.d)))
    ts = 10.0 ** -np.arange(5, 11)                  # O(t) remainder < 2e-6 from t = 1e-5
    gg = logi.gap(logi.b_star + ts[:, None] * db, logi.A_star + ts[:, None, None] * E)
    ratio = gg / ts ** 2
    assert np.all(gg > 0)
    assert np.abs(ratio / ratio[0] - 1).max() < 1e-4      # naive F - F* is 0 below t = 1e-8


def test_logistic_mc_oracle_matches_samples_form(logi):
    rng = np.random.default_rng(5)
    b, A = _rand_states(rng, logi, 3, spread=0.3)
    X = rng.normal(size=(3, 50, logi.d))
    p1, M1 = logi.oracle_mc(b, A, X)
    p2, M2 = logi.oracle_from_samples(b, A, X)
    assert np.abs(p1 - p2).max() < 1e-12 and np.abs(M1 - M2).max() < 1e-12


@pytest.mark.parametrize("m", [1, 10])
def test_logistic_assumption_O(logi, m):
    r"""Unbiasedness and the lift-norm error ``E||p_hat - p||^2 + E||sym((M_hat - M) A)||_F^2
    <= 2 L^2 ||A||_F^2 / m`` (Prop. single_sample_oracles divided by m)."""
    rng = np.random.default_rng(6)
    b, A = _rand_states(rng, logi, 4, spread=0.5)
    pe, Me = logi.oracle_exact(b, A)
    n = 4000
    gen = np.random.default_rng(7)
    err = np.empty((n, 4))
    psum = np.zeros_like(pe)
    for i in range(n):
        X = np.stack([logi.draw(gen, m) for _ in range(4)])
        p, M = logi.oracle_mc(b, A, X)
        psum += p
        eA = LA.sym((M - Me) @ A)
        err[i] = ((p - pe) ** 2).sum(1) + (eA * eA).sum(axis=(1, 2))
    bound = 2 * logi.L ** 2 * (A * A).sum(axis=(1, 2)) / m
    mean, se = err.mean(0), err.std(0) / math.sqrt(n)
    assert np.all(mean + 5 * se <= bound)
    bias = psum / n - pe
    assert np.all(np.abs(bias) < 5 * np.sqrt(mean[:, None] / n) + 1e-12)


# --------------------------------------------------------------------------- feature scale
def test_feature_scale_one_changes_nothing(logi):
    P = PR.make_problem("logistic", feature_scale=1.0)
    assert np.array_equal(P.Phi, logi.Phi) and P.L == logi.L and P.F_star == logi.F_star
    assert np.array_equal(P.b_star, logi.b_star) and np.array_equal(P.A_star, logi.A_star)


def test_feature_scale_draws_the_feature_with_sd_s(logi):
    """Feature j ~ N(0, s^2), then lambda_max(X^T X) = 1, then the labels.  At s = 0.3 no label
    of seed 0 changes, so the data are Diao's with the feature multiplied by s, times the factor
    that restores the normalization (L = 1/4), and kappa_loc, invariant under x -> c x, is that
    of Diao's data with the feature multiplied by s (131.7; 98.88 at s = 1)."""
    s = 0.3
    rng = np.random.default_rng(0)
    th = rng.multivariate_normal(np.zeros(10), np.eye(10))
    Z = rng.multivariate_normal(np.zeros(10), np.eye(10), size=20)
    u = rng.random(20)
    Z[:, -1] *= s
    X = Z / np.sqrt(np.linalg.eigvalsh(Z.T @ Z).max())
    Y = (u < expit(X @ th)).astype(float)
    P = PR.LogisticProblem(feature_scale=s)
    assert np.array_equal(P.X, X) and np.array_equal(P.Y, Y) and np.array_equal(Y, logi.Y)
    assert P.L == pytest.approx(0.25, rel=1e-14)
    D = np.ones(logi.d)
    D[-1] = s
    E = PR.LogisticProblem(Phi=logi.Phi * D)         # Diao's data, the feature times s
    assert np.allclose(P.Phi, math.sqrt(0.25 / E.L) * E.Phi, rtol=1e-13, atol=0)
    f, fe = P.facts(), E.facts()
    assert f["kappa_loc"] == pytest.approx(fe["kappa_loc"], rel=1e-8)
    assert f["kappa_loc"] == pytest.approx(131.7, rel=1e-3) and f["feature_scale"] == s
    assert logi.facts()["kappa_loc"] == pytest.approx(98.88, rel=1e-3)
    with pytest.raises(ValueError, match="positive"):
        PR.LogisticProblem(feature_scale=0.0)


def test_feature_scale_reaches_the_documented_kappa_loc():
    """The values in the docstring and the CLI help: kappa_loc = 1e3 / 1e4 at s = 0.0908 / 0.0281
    (one label of seed 0 differs from Diao's there)."""
    for s, kappa in ((0.0908, 1e3), (0.0281, 1e4)):
        P = PR.LogisticProblem(feature_scale=s)
        assert P.data_seed == 0 and P.facts()["kappa_loc"] == pytest.approx(kappa, rel=2e-3)


def test_feature_scale_screens_its_own_data():
    """The labels come after the scaling, so the screening depends on s: from seed 2 at
    s = 0.0251, only the separable seed 2 is rejected and seed 3 is used, although at s = 1
    seed 3 is nearly separable (``test_seed_screening``)."""
    P = PR.LogisticProblem(data_seed=2, feature_scale=0.0251)
    assert P.rejected_seeds == [2] and P.data_seed == 3


def test_feature_scale_rejects_bad_input(logi):
    with pytest.raises(ValueError, match="given Phi"):
        PR.LogisticProblem(Phi=logi.Phi, feature_scale=0.3)
    with pytest.raises(ValueError, match="out of range"):
        PR.LogisticProblem(feature_scale=0.3, scaled_feature=10)


def test_bw_hessian_spectrum_matches_the_gaussian_closed_form():
    """For a Gaussian target with precision eigenvalues l_i: {l_i} U {l_i + l_j, i <= j}."""
    Q = PR.QuadraticProblem()
    lam = np.linalg.eigvalsh(np.linalg.inv(Q.A_star @ Q.A_star))
    d = lam.size
    ref = np.sort(np.concatenate([lam, [lam[i] + lam[j] for i in range(d) for j in range(i, d)]]))
    w = Q.bw_hessian_spectrum()
    assert np.max(np.abs(w / ref - 1)) < 1e-7
    assert Q.L / w[0] == pytest.approx(Q.L / Q.alpha, rel=1e-7)
