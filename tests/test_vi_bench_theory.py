r"""The theory module itself.

The bound formulas are re-derived by hand here for one instance, the theory steps are checked
to minimize the bound they come from over the admissible set, and the relation between Diao et
al.'s stated and proof forms is pinned.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vi_bench import problems as PR
from vi_bench import theory as TH
from vi_bench import weights as W


@pytest.fixture(scope="module")
def facts_q():
    return PR.QuadraticProblem().facts()


@pytest.fixture(scope="module")
def facts_l():
    return PR.LogisticProblem().facts()


def test_constants_by_hand(facts_l, facts_q):
    for f in (facts_l, facts_q):
        L = f["L"]
        for m in (1, 7, 100):
            c = TH.make_consts(f, m)
            s2 = 2 * L ** 2 / m
            z0 = math.sqrt(f["d"])                                    # zeta(T_0) = ||I||_F
            assert c.sigma2 == pytest.approx(s2) and c.zeta0 == pytest.approx(z0)
            assert c.sigmabar2 == pytest.approx(2 * s2 * ((z0 + f["R"]) ** 2 + f["R2"]))
    c = TH.make_consts(facts_q, 4, "sharp")
    assert c.sigma2 == pytest.approx(facts_q["L"] ** 2 / 4)
    assert TH.make_consts(facts_q, None).sigmabar2 == 0.0


def test_det_factor_bounds_gamma_of_the_weights():
    r"""``16/(k+1)^2 e^{-(k+1) sqrt(q)/2}`` bounds the paper's
    ``gamma_k = prod_{j<=k} (1 - q t_j) / t_k^2`` for the weights the solvers use."""
    k = np.arange(1, 50)
    assert np.allclose(TH.det_factor(k, 0.0), 16 / (k + 1) ** 2)
    kk = np.arange(1, 3001)
    for q in (0.0, 1e-6, 1e-3, 0.05, 0.5):
        t = W.cp_weights(np.array(q), 3000)[0][1:]
        gamma = np.cumprod(1 - q * t) / t ** 2
        assert np.all(gamma <= TH.det_factor(kk, q) * (1 + 1e-12)), q


def test_thmA_formula(facts_l, facts_q):
    c = TH.make_consts(facts_l, None)
    h, k = 0.7 / c.L, 13
    assert TH.thmA_gap(c, k, h) == pytest.approx(8 * c.R2 / (h * (k + 1) ** 2))
    c = TH.make_consts(facts_q, None)
    h = 0.7 / c.L
    want = 8 * c.R2 / (h * (k + 1) ** 2) * math.exp(-(k + 1) * math.sqrt(c.alpha * h) / 2)
    assert TH.thmA_gap(c, k, h) == pytest.approx(want, rel=1e-12)
    assert TH.thmA_dist(c, k, h) == pytest.approx(2 / c.alpha * want, rel=1e-12)


def test_thmB_formula_by_hand(facts_q):
    c = TH.make_consts(facts_q, 10)

    def by_hand(h, k):
        q = c.alpha * h
        det = 8 * c.R2 / (h * (k + 1) ** 2) * math.exp(-(k + 1) * math.sqrt(q) / 2)
        return det + 2 * c.sigmabar2 * h * min(k, q ** -0.5)

    for k in (30, 2000):
        cap_k = 1 / (2 * math.sqrt(c.sigma2) * k ** 1.5)
        cap_sc = c.alpha ** 3 / (64 * c.sigma2 ** 2)
        #  alpha > 0: either step condition suffices, so every step below the larger cap is
        #  admitted (k = 30: the horizon cap is the larger one; k = 2000: the strongly convex
        #  one, where the noise term runs on q^{-1/2} < k)
        lo, hi = sorted((cap_k, cap_sc))
        assert (hi == cap_k) == (k == 30)
        assert hi < 1 / (2 * c.L) and TH.thmB_cap(c, k) == pytest.approx(hi)
        for h in (0.5 * lo, lo, hi):
            b, adm = TH.thmB(c, k, h)
            assert adm[0] and b[0] == pytest.approx(by_hand(h, k), rel=1e-12), (k, h)
        assert not TH.thmB(c, k, 1.01 * hi)[1][0]
    assert (c.alpha * hi) ** -0.5 < k


@pytest.mark.parametrize("which", ["q", "l"])
def test_theory_step_minimizes_its_bound(facts_q, facts_l, which):
    f = facts_q if which == "q" else facts_l
    for m in (1, 10, 1000):
        c = TH.make_consts(f, m)
        for K in (1, 10, 100, 3000):
            st = TH.bw_theory_step(c, K)
            assert st.h <= st.cap * (1 + 1e-12)
            b, adm = TH.thmB(c, K, st.h)
            assert adm[0] and b[0] == pytest.approx(st.bound, rel=1e-9)
            grid = np.geomspace(st.cap * 1e-10, st.cap, 20001)
            bg, ag = TH.thmB(c, K, grid)
            assert st.bound <= bg[ag].min() * (1 + 1e-6)


def test_closed_form_convex_step(facts_l):
    c = TH.make_consts(facts_l, 5)
    for K in (3, 50, 2000):
        st = TH.bw_theory_step(c, K)
        hstar = 2 * c.R / (math.sqrt(c.sigmabar2) * (K + 1) * math.sqrt(K))
        assert st.h == pytest.approx(min(hstar, TH.thmB_cap(c, K)), rel=1e-12)
        #  the step of the paper's proof, R/(sigma_bar K^{3/2}), meets the horizon condition
        #  (sigma_bar >= 2 sigma R)
        assert c.R / (math.sqrt(c.sigmabar2) * K ** 1.5) <= 1 / (2 * math.sqrt(c.sigma2) * K ** 1.5)


def test_diao_sum_and_forms(facts_l, facts_q):
    c = TH.make_consts(facts_l, 3)
    N, eta = 57, 0.3 / c.L
    cc = 24 * c.L ** 3 * c.lmax_Sigma_star / 3
    S = sum(math.exp(-k * cc * eta ** 2) for k in range(1, N + 1))
    by_hand = c.W0sq / (2 * eta * S) + 6 * c.L * eta * c.d / 3
    assert TH.diao_stoch_convex(c, N, eta)[0] == pytest.approx(by_hand, rel=1e-12)
    #  strongly convex: the exact geometric sum exceeds the rounded statement by ~alpha eta/4
    #  (in the stationary regime, where the transient e^{-alpha N eta/2} W_0^2 has died out;
    #  at finite N the proof's factor 1 - e^{-alpha N eta/2} can make it the smaller one)
    c = TH.make_consts(facts_q, 2)
    eta = TH.diao_cap(c)
    N = 10 ** 10
    proof = TH.diao_stoch_sc(c, N, eta)[0]
    stated = TH.diao_stoch_sc(c, N, eta, form="stated")[0]
    assert proof > stated
    assert (proof - stated) / stated == pytest.approx(c.alpha * eta / 4, rel=0.05)


def test_fb_theory_steps(facts_q, facts_l):
    for f in (facts_q, facts_l):
        for m in (None, 1, 10):
            c = TH.make_consts(f, m)
            for K in (5, 500):
                st = TH.fb_theory_step(c, K)
                assert st.h <= st.cap * (1 + 1e-12)
                if m is None:
                    assert st.h == pytest.approx(1 / c.L)
                elif c.alpha > 0:
                    assert st.metric == "w2sq"
                else:
                    assert st.metric == "min_gap" and "best iterate" in st.source


def test_bound_at_lists_only_admissible_statements(facts_q):
    c = TH.make_consts(facts_q, 1)
    big = 0.5 / c.L
    assert TH.bound_at("bw-fista", c, 100, big) == {}            # far above both caps
    small = TH.thmB_cap(c, 100) / 2
    out = TH.bound_at("bw-fista", c, 100, small)
    assert set(out) == {"gap", "lift_dist2"}
    cd = TH.make_consts(facts_q, None)
    assert set(TH.bound_at("fb-gvi", cd, 100, 1 / c.L)) == {"w2sq", "gap"}
    assert TH.bound_at("fb-gvi", cd, 100, 2 / c.L) == {}
