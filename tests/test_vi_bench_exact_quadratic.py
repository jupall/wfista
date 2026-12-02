r"""Exact expectations on the quadratic, and Theorem B checked
**exactly** (no Monte Carlo error) at every admissible ``(h, k)`` of a grid.

Theory checked: Thm B and its distance bound ``E W_2^2 <= (2/alpha) x bound``, for the paper's
constants (``sigma^2 = 2L^2/m``) and the sharp ones (``L^2/m``); Diao et al. Thm 5.8 (proof
form, batch ``m``) for FB-GVI.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vi_bench import algorithms as AL
from vi_bench import exact_quadratic as EX
from vi_bench import problems as PR
from vi_bench import theory as TH


@pytest.fixture(scope="module")
def quad():
    return PR.QuadraticProblem()


@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi", "bw-fista-q0"])
def test_exact_oracle_limit_matches_runs(quad, method):
    h = np.array([0.03, 0.4, 1.0]) / quad.L
    ks = np.array([0, 1, 2, 7, 30, 120])
    ex = EX.expected(quad, method, h, 120, None, ks=ks)
    for j, K in enumerate(ks):
        res = AL.run(quad, method, h, int(K))
        ev = AL.evaluate(quad, res)
        assert np.allclose(ex["gap"][j], ev["gap"], rtol=1e-9, atol=1e-25), K
        assert np.allclose(ex["w2sq"][j], ev["w2sq"], rtol=1e-8, atol=1e-25), K
        assert np.all(ex["var_gap"][j] == 0.0)


@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi"])
@pytest.mark.parametrize("m", [1, 6])
@pytest.mark.parametrize("K", [4, 25])
def test_monte_carlo_agrees_with_exact(quad, method, m, K):
    h = np.array([0.02, 0.2, 1.0]) / quad.L
    n = 1500
    ex = EX.expected(quad, method, h, K, m)
    hh = np.repeat(h, n)
    seeds = np.tile(np.arange(n), len(h))
    gens = [np.random.default_rng([2026, m, K, i]) for i in range(n)]
    res = AL.run(quad, method, hh, K, oracle="stoch", m=m, gens=gens, seed_index=seeds)
    ev = AL.evaluate(quad, res)
    g = ev["gap"].reshape(len(h), n)
    w = ev["w2sq"].reshape(len(h), n)
    z_gap = (g.mean(1) - ex["gap"][0]) / np.sqrt(ex["var_gap"][0] / n)
    z_w2 = (w.mean(1) - ex["w2sq"][0]) / (w.std(1) / math.sqrt(n))
    assert np.all(np.abs(z_gap) < 4.5), z_gap
    assert np.all(np.abs(z_w2) < 4.5), z_w2
    assert np.allclose(g.var(1), ex["var_gap"][0], rtol=0.25)


def _admissible_ks(c, h, K):
    ks = np.arange(1, K + 1)
    ok = np.array([TH.thmB(c, int(k), h)[1][0] for k in ks])
    return ks[ok]


@pytest.mark.parametrize("constants", ["manuscript", "sharp"])
@pytest.mark.parametrize("m", [1, 10, 100])
def test_thmB_holds_exactly(quad, constants, m):
    c = TH.make_consts(quad.facts(), m, constants)
    K = 1500
    caps = sorted({TH.thmB_cap(c, 1), TH.thmB_cap(c, 40), TH.thmB_cap(c, K)})
    hs = np.unique(np.concatenate([np.geomspace(cp * 1e-3, cp, 4) for cp in caps]))
    ks = np.arange(K + 1)
    worst = 0.0
    for method in ("bw-fista",):
        ex = EX.expected(quad, method, hs, K, m, ks=ks)
        for j, h in enumerate(hs):
            kk = _admissible_ks(c, h, K)
            if len(kk) == 0:
                continue
            bounds = np.array([TH.thmB(c, int(k), h)[0][0] for k in kk])
            eg = ex["gap"][kk, j]
            ew = ex["w2sq"][kk, j]
            assert np.all(eg <= bounds), (h, kk[np.argmax(eg / bounds)])
            assert np.all(ew <= 2.0 / c.alpha * bounds)
            worst = max(worst, float(np.max(eg / bounds)))
    assert 0 < worst <= 1


@pytest.mark.parametrize("m", [1, 10, 100])
def test_diao_58_holds_exactly(quad, m):
    c = TH.make_consts(quad.facts(), m)
    cap = TH.diao_cap(c)
    hs = np.geomspace(cap * 1e-3, cap, 5)
    K = 3000
    ks = np.arange(1, K + 1)
    ex = EX.expected(quad, "fb-gvi", hs, K, m, ks=ks)
    for j, h in enumerate(hs):
        b = TH.diao_stoch_sc(c, ks, h)
        assert np.all(ex["w2sq"][:, j] <= b)


def test_thmB_caps(quad):
    r"""On this instance Thm B's strongly convex cap ``alpha^3/(64 sigma^4)`` is tiny (``h L ~
    1.4e-7`` at ``m = 1``), but the horizon cap ``1/(2 sigma k^{3/2})`` applies for ``alpha > 0``
    too and is the step cap up to ``k ~ 2e4``."""
    c = TH.make_consts(quad.facts(), 1)
    cap_sc = c.alpha ** 3 / (64 * c.sigma2 ** 2)
    assert cap_sc * c.L < 2e-7
    cap_10 = 1 / (2 * math.sqrt(c.sigma2) * 10 ** 1.5)
    assert TH.thmB_cap(c, 10) == pytest.approx(min(1 / (2 * c.L), cap_10)) and cap_10 > 1e4 * cap_sc
    assert TH.thmB_cap(c, 10 ** 6) == pytest.approx(cap_sc)


# ---------------------------------------------------------------- precision below the float floor
def _mp_expected_det(quad, method, gamma, ks, dps=80):
    r"""The exact-oracle recursion in ``mpmath`` (``dps`` digits): the reference."""
    import mpmath as mp
    mp.mp.dps = dps
    a = [mp.mpf(float(x)) for x in quad.a]
    ct = quad.basis.T @ (np.zeros(quad.d) - quad.c)
    h = mp.mpf(float(gamma)) / mp.mpf(float(quad.L))
    root = lambda x: (x + mp.sqrt(x * x + 4 * h)) / 2
    mean = [mp.mpf(float(c)) for c in ct]
    al = [mp.mpf(float(quad.init_scale))] * quad.d
    r = [1 - h * ai for ai in a]
    gap = lambda: sum(ai / 2 * mi ** 2 + (ai * l * l - 1 - mp.log(ai * l * l)) / 2
                      for ai, mi, l in zip(a, mean, al))
    out = {}
    if method == "fb-gvi":
        for k in range(1, max(ks) + 1):
            mean = [ri * mi for ri, mi in zip(r, mean)]
            al = [root(ri * l) for ri, l in zip(r, al)]
            if k in ks:
                out[k] = gap()
        return out
    q = mp.mpf(float(quad.alpha)) * h
    t = mp.mpf(0)
    mean_p, al_p = list(mean), list(al)
    for k in range(1, max(ks) + 1):
        tn = (1 - q * t * t + mp.sqrt((1 - q * t * t) ** 2 + 4 * t * t)) / 2
        beta = (t - 1) / tn * (1 - q * tn) / (1 - q)
        t = tn
        aY = [l + beta * (l - lp) for l, lp in zip(al, al_p)]
        mY = [mi + beta * (mi - mp_) for mi, mp_ in zip(mean, mean_p)]
        al_p, mean_p = al, mean
        al = [root(ri * y) for ri, y in zip(r, aY)]
        mean = [ri * y for ri, y in zip(r, mY)]
        if k in ks:
            out[k] = gap()
    return out


@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi"])
@pytest.mark.parametrize("gamma", [1.0, 0.3])
def test_exact_recursion_keeps_precision_below_the_float_floor(quad, method, gamma):
    r"""The error-variable recursion agrees with an 80-digit reference to ~1e-9 relative even
    where the gap is ~1e-100, i.e. ~70 orders below what float64 iterates can reach."""
    ks = [20, 100, 300, 600]
    ref = _mp_expected_det(quad, method, gamma, ks)
    ex = EX.expected(quad, method, [gamma / quad.L], max(ks), None, ks=np.array(ks))
    for j, k in enumerate(ks):
        want = float(ref[k])
        got = float(ex["gap"][j, 0])
        assert got == pytest.approx(want, rel=1e-9), (k, got, want)
    if method == "bw-fista" and gamma == 1.0:
        assert float(ref[600]) < 1e-90                # far below the float64 floor of the runs


@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi"])
@pytest.mark.parametrize("gamma", [3.90625e-15, 1e-4, 1.0])
def test_exact_recursion_rounding_stays_within_the_reports_resolution(method, gamma):
    r"""The recursion's relative error grows with the horizon (like ``K eps``, and like
    ``K^2 eps`` under momentum) and stays below ``K^2 eps``, the share of the resolution
    ``report.float_resolution`` grants it, on the default ``kappa = 1e4`` quadratic against a
    40-digit reference.  ``hL = 3.9e-15`` is Thm B's strongly convex step cap at ``m = 1``: the
    iterate barely moves, the worst case (the rounding of ``r = 1 - h a`` misstates the progress
    itself)."""
    from vi_bench import report as RP
    quad = PR.QuadraticProblem(d=8, kappa=1e4, center=0.3, normalization="fixed_L")
    ks = [100, 1000, 3000]
    ref = _mp_expected_det(quad, method, gamma, ks, dps=40)
    ex = EX.expected(quad, method, [gamma / quad.L], max(ks), None, ks=np.array(ks))["gap"][:, 0]
    for k, got in zip(ks, ex):
        want = float(ref[k])
        assert abs(got - want) <= (RP.float_resolution(k) - RP.SIM_REL) * want, (k, got, want)


def test_sanity_check_separates_float_resolution_from_monte_carlo_error():
    r"""A frozen cell (tiny step: standard error ~1e-10, deviation ~6e-7 of the gap from the
    recursion's rounding at ``K = 1e5``) is not flagged; a moving cell 8 standard errors off is."""
    from vi_bench import report as RP
    frozen = dict(method="bw-fista", regime="theory", m=1, K=100000, gamma=3.9e-15,
                  gap_n=16, gap_mean=15.118445508, exact_gap=15.118454437, exact_gap_sd=1.23e-9)
    moving = dict(method="fb-gvi", regime="tuned", m=10, K=100, gamma=0.1,
                  gap_n=16, gap_mean=1.2, exact_gap=1.0, exact_gap_sd=0.1)
    _, out = RP._sanity({"oracle": "stoch"}, {"summary": [frozen, moving]})
    assert out["n_float"] == 1
    assert [row[0] for row in out["listed"]] == ["FB-GVI"]
    assert out["max_z"] == pytest.approx(8.0, rel=1e-6)
