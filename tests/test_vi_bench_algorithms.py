r"""The batched solvers.

Implementation checks: batched = one run at a time; common random numbers; fresh runs are
prefixes of longer exact-oracle runs.

Theory checks (exact oracle): Thm A (the paper's deterministic guarantee) along the whole path
for every step ``h <= 1/L`` -- ``F(mu_k) - F* <= 8 R^2/(h (k+1)^2) exp(-(k+1) sqrt(q)/2)`` and,
by strong convexity, ``||T_k - T*||^2 <= (2/alpha)`` times it -- and Diao et al.'s Thm 5.2
(convex) / 5.4 (strongly convex) for FB-GVI.
"""

from __future__ import annotations

import numpy as np
import pytest

from vi_bench import algorithms as AL
from vi_bench import problems as PR
from vi_bench import theory as TH


@pytest.fixture(scope="module")
def quad():
    return PR.QuadraticProblem()


@pytest.fixture(scope="module")
def logi():
    return PR.LogisticProblem()


def _gens(n, base=123):
    return [np.random.default_rng([base, i]) for i in range(n)]


# ---------------------------------------------------------------- implementation
@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi"])
@pytest.mark.parametrize("oracle", ["det", "stoch"])
@pytest.mark.parametrize("pname", ["quad", "logi"])
def test_batched_equals_single(request, method, oracle, pname):
    P = request.getfixturevalue(pname)
    h = np.array([0.05, 0.3, 1.0, 0.3]) / P.L
    seeds = np.array([0, 0, 1, 1])
    kw = dict(oracle=oracle)
    if oracle == "stoch":
        kw.update(m=3, gens=_gens(2), seed_index=seeds)
    res = AL.run(P, method, h, 25, **kw)
    for r in range(4):
        kw1 = dict(oracle=oracle)
        if oracle == "stoch":
            kw1.update(m=3, gens=[_gens(2)[seeds[r]]], seed_index=np.array([0]))
        one = AL.run(P, method, h[r:r + 1], 25, **kw1)
        assert np.abs(one.b[0] - res.b[r]).max() < 1e-12
        assert np.abs(one.A[0] - res.A[r]).max() < 1e-12


def test_q0_ablation_equals_bw_fista_when_alpha_is_zero(logi):
    h = [0.5 / logi.L]
    a = AL.run(logi, "bw-fista", h, 40)
    b = AL.run(logi, "bw-fista-q0", h, 40)
    assert np.array_equal(a.b, b.b) and np.array_equal(a.A, b.A)


@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi"])
def test_quadratic_stochastic_covariances_are_deterministic(quad, method):
    h = np.array([0.1, 0.5, 1.0]) / quad.L
    det = AL.run(quad, method, h, 60)
    sto = AL.run(quad, method, h, 60, oracle="stoch", m=1, gens=_gens(3),
                 seed_index=np.arange(3))
    assert np.abs(det.A - sto.A).max() < 1e-13          # the Hessian part is exact
    assert np.abs(det.b - sto.b).max() > 1e-3           # the mean is noisy


@pytest.mark.parametrize("pname", ["quad", "logi"])
def test_common_random_numbers(request, pname):
    P = request.getfixturevalue(pname)
    h = np.full(4, 0.3 / P.L)
    res = AL.run(P, "bw-fista", h, 30, oracle="stoch", m=2, gens=_gens(2),
                 seed_index=np.array([0, 0, 1, 1]))
    assert np.array_equal(res.b[0], res.b[1]) and np.array_equal(res.b[2], res.b[3])
    assert np.abs(res.b[0] - res.b[2]).max() > 1e-6
    #  same seed keys in a new call => identical runs (fresh generators, same streams)
    res2 = AL.run(P, "bw-fista", h[:2], 30, oracle="stoch", m=2, gens=_gens(2),
                  seed_index=np.array([0, 1]))
    assert np.array_equal(res2.b[0], res.b[0]) and np.array_equal(res2.b[1], res.b[2])


@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi"])
@pytest.mark.parametrize("pname", ["quad", "logi"])
def test_fresh_run_equals_prefix_of_longer_exact_run(request, method, pname):
    P = request.getfixturevalue(pname)
    h = np.array([0.4, 1.0]) / P.L
    long = AL.run(P, method, h, 80, track_k=[0, 33, 80])
    short = AL.run(P, method, h, 33)
    g_short = AL.evaluate(P, short)["gap"]
    assert np.allclose(long.track_gap[1], g_short, rtol=1e-12, atol=1e-300)
    assert np.all(short.iters == 33) and np.all(long.iters == 80)


def test_divergence_is_flagged(quad):
    res = AL.run(quad, "fb-gvi", np.array([0.5, 50.0]) / quad.L, 200)
    ev = AL.evaluate(quad, res)
    assert res.alive.tolist() == [True, False]
    assert np.isfinite(ev["gap"][0]) and ev["gap"][1] == np.inf and ev["diverged"][1]
    assert 0 < res.iters[1] < 200


# ---------------------------------------------------------------- theory
GAMMAS = [0.05, 0.3, 1.0]


@pytest.mark.parametrize("pname", ["quad", "logi"])
def test_thmA_holds_along_exact_paths(request, pname):
    P = request.getfixturevalue(pname)
    c = TH.make_consts(P.facts(), None)
    K = 400 if pname == "quad" else 250
    ks = np.arange(K + 1)
    h = np.array(GAMMAS) / P.L
    res = AL.run(P, "bw-fista", h, K, track_k=ks)
    for j, hj in enumerate(h):
        g = res.track_gap[1:, j]
        bound = TH.thmA_gap(c, ks[1:], hj)
        assert np.all(g <= bound * (1 + 1e-10) + 1e-14), (pname, hj)
    if P.alpha > 0:
        #  ||T_k - T*||^2 <= (2/alpha) x Thm A's bound at a few fresh horizons
        for K2 in (1, 5, 30, 120):
            r2 = AL.run(P, "bw-fista", h, K2)
            dist = AL.evaluate(P, r2)["lift_dist2"]
            assert np.all(dist <= TH.thmA_dist(c, K2, h) * (1 + 1e-10)), K2


def test_diao_52_holds_for_fbgvi_on_logistic(logi):
    c = TH.make_consts(logi.facts(), None)
    K = 300
    ks = np.arange(K + 1)
    h = np.array(GAMMAS) / logi.L
    res = AL.run(logi, "fb-gvi", h, K, track_k=ks)
    for j, hj in enumerate(h):
        assert np.all(res.track_gap[1:, j] <= TH.diao_det_gap(c, ks[1:], hj) * (1 + 1e-10))


def test_diao_54_holds_for_fbgvi_on_quadratic(quad):
    c = TH.make_consts(quad.facts(), None)
    h = np.array(GAMMAS) / quad.L
    for K in (1, 3, 10, 40, 160):
        r = AL.run(quad, "fb-gvi", h, K)
        ev = AL.evaluate(quad, r)
        assert np.all(ev["w2sq"] <= TH.diao_det_w2(c, K, h) * (1 + 1e-10)), K
        assert np.all(ev["gap"] <= TH.diao_det_gap_sc(c, K, h) * (1 + 1e-10)), K
