r"""The guarantees the experiments are compared with, and the steps they prescribe.

BW-FISTA (``alpha`` is the paper's ``ell``; ``alpha_H = 0`` on the BW lift with the negative
entropy as the proximable part, so ``q = alpha h``), as stated in the manuscript of 2026-11-29:

* **Thm A**, the paper's deterministic W-FISTA guarantee (``h <= 1/L``, ``q = h alpha <= 1``; the
  weights need ``q < 1``): for every ``k >= 1``,
  ``F(mu_k) - F* <= 8 R^2/(h (k+1)^2) exp(-(k+1) sqrt(q)/2)``.  If ``alpha > 0``, strong
  convexity also gives ``||T_k - T*||^2 <= (2/alpha)`` times this bound (checked too, though the
  theorem does not state it).
* **Thm B**, the paper's stochastic W-FISTA guarantee (``Thm B (conference)`` in the outputs):
  ``h <= 1/(2L)`` and either ``h <= 1/(2 sigma k^{3/2})``, or ``alpha > 0`` and
  ``h <= alpha^3/(64 sigma^4)``; then
  ``E F(mu_k) - F* <= 8 R^2/(h (k+1)^2) exp(-(k+1) sqrt(q)/2) + 2 sigma_bar^2 h min{k, q^{-1/2}}``.
  If ``alpha > 0``, strong convexity also gives ``E W_2^2 <= E||T_k - T*||^2 <= (2/alpha)`` times
  this bound (checked too, though the theorem does not state it).

Oracle constants (the paper's stochastic oracle, variance ``<= sigma^2 zeta(T)^2``, with the
single-sample constant of its BW oracle divided by the batch size ``m``): ``sigma^2 = 2 L^2/m``,
``zeta(T) = ||A||_F``, hence ``sigma_bar^2 = 2 sigma^2 [(zeta(T_0) + R)^2 + R^2]``.
``constants="sharp"`` replaces ``2 L^2`` by the problem's own constant (``L^2`` on the quadratic,
whose Hessian part is exact).

FB-GVI (Diao, Balasubramanian, Chewi & Salim, ICML 2023; ``beta = L``):

* Thm 5.2 (convex, exact, ``eta <= 1/beta``): ``F(p_N) - F* <= W_0^2/(2 N eta)``.
* Thm 5.4 (SC, exact, ``eta <= 1/beta``): ``W_2^2(p_N) <= exp(-alpha N eta) W_0^2``.
* Thm 5.7 (convex, stochastic, ``eta <= 1/(2 beta)``), **best iterate**:
  ``E min_{1<=k<=N} F(p_k) - F* <= W_0^2/(2 eta S_N) + 6 beta eta d / m``,
  ``S_N = sum_{k=1}^N exp(-k c eta^2 / m)``, ``c = 24 beta^3 lambda_max(Sigma*)`` (the bound the
  proof establishes, App. F.3; the theorem states the weaker ``2W^2/(N eta) + 2 c eta W^2 +
  12 beta eta d``).
* Thm 5.8 (SC, stochastic, ``eta <= min{1/(2 beta), m alpha^2/(48 beta^3)}``), last iterate:
  ``E W_2^2(p_N) <= e^{-alpha N eta/2} W_0^2 + (12 beta eta^2 d/m)(1 - e^{-alpha N eta/2})/
  (1 - e^{-alpha eta/2})`` (the exact geometric sum of App. F.4; the theorem rounds it to
  ``24 beta eta d / alpha``, which is slightly *smaller*).
* The batch-``m`` versions (variance ``/m``: ``c -> c/m``, ``d``-terms ``/m``, SC cap ``x m``) are
  **our** extension; ``m = 1`` is the paper's statement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

CONSTANT_VARIANTS = ("manuscript", "sharp")
#  Thm B's label in the outputs (checks.csv, summary.csv, problem.json), as in the shipped runs
THM_B = "Thm B (conference)"


# ===========================================================================
#  constants
# ===========================================================================
@dataclass(frozen=True)
class Consts:
    L: float
    alpha: float
    R2: float
    d: int
    tr_Sigma_star: float
    lmax_Sigma_star: float
    W0sq: float
    m: int | None = None            # None = exact oracle
    sigma2: float = 0.0             # sigma^2 of the oracle: variance <= sigma^2 zeta(T)^2
    zeta0: float = 0.0              # zeta(T_0) = ||A_0||_F

    @property
    def R(self):
        return math.sqrt(self.R2)

    @property
    def sigmabar2(self):
        """``sigma_bar^2 = 2 sigma^2 [(zeta(T_0) + R)^2 + R^2]``."""
        return 2.0 * self.sigma2 * ((self.zeta0 + self.R) ** 2 + self.R2)

    def as_dict(self):
        return dict(L=self.L, alpha=self.alpha, R2=self.R2, d=self.d,
                    tr_Sigma_star=self.tr_Sigma_star, lmax_Sigma_star=self.lmax_Sigma_star,
                    W0sq=self.W0sq, m=self.m, sigma2=self.sigma2, zeta0=self.zeta0,
                    sigmabar2=self.sigmabar2)


def make_consts(facts: dict, m: int | None, constants: str = "manuscript") -> Consts:
    """A problem's constants (its ``facts()``) for batch size ``m`` (``None``: exact oracle)."""
    if constants not in CONSTANT_VARIANTS:
        raise ValueError(f"constants must be one of {CONSTANT_VARIANTS}")
    base = dict(L=facts["L"], alpha=facts["alpha"], R2=facts["R2"], d=facts["d"],
                tr_Sigma_star=facts["tr_Sigma_star"], lmax_Sigma_star=facts["lmax_Sigma_star"],
                W0sq=facts["W0sq"], zeta0=facts["zeta_id"])
    if m is None:
        return Consts(**base)
    unit = 2.0 * facts["L"] ** 2 if constants == "manuscript" else facts["sigma_b2_sharp_unit"]
    return Consts(**base, m=int(m), sigma2=unit / m)


# ===========================================================================
#  BW-FISTA
# ===========================================================================
def det_factor(k, q):
    r"""``16/(k+1)^2 exp(-(k+1) sqrt(q)/2)``, the paper's bound on its ``gamma_k`` (broadcasts);
    ``det_factor R^2/(2h)`` is the deterministic term of Thm A and Thm B."""
    k = np.asarray(k, dtype=float)
    q = np.asarray(q, dtype=float)
    return 16.0 / (k + 1.0) ** 2 * np.exp(-(k + 1.0) * np.sqrt(q) / 2.0)


def thmA_gap(c: Consts, k, h):
    """Thm A: ``8 R^2/(h (k+1)^2) exp(-(k+1) sqrt(q)/2)`` (``alpha_H = 0``)."""
    h = np.asarray(h, dtype=float)
    return det_factor(k, c.alpha * h) * c.R2 / (2.0 * h)


def thmA_dist(c: Consts, k, h):
    """``||T_k - T*||^2 <= (2/alpha)`` times Thm A's bound for ``alpha > 0`` (strong convexity;
    ``inf`` otherwise)."""
    h = np.asarray(h, dtype=float)
    if c.alpha > 0:
        return 2.0 / c.alpha * thmA_gap(c, k, h)
    return np.full(np.broadcast(np.asarray(k), h).shape, np.inf)


def thmA_admissible(c: Consts, h):
    """Thm A's step conditions ``h <= 1/L``, ``alpha h < 1`` (the paper allows ``q = 1``, which
    the weights exclude; the factor ``1 + 1e-12``, here and below, admits a step computed as
    exactly the cap)."""
    h = np.asarray(h, dtype=float)
    return (h <= 1.0 / c.L * (1 + 1e-12)) & (c.alpha * h < 1.0)


def _caps(c: Consts, k):
    """``(1/(2 sigma k^{3/2}), alpha^3/(64 sigma^4))`` (``inf`` when ``sigma = 0``; the second
    is ``0`` when ``alpha = 0``)."""
    s = math.sqrt(c.sigma2)
    cap_k = np.inf if s == 0 else 1.0 / (2.0 * s * float(k) ** 1.5)
    if c.alpha > 0:
        cap_sc = np.inf if s == 0 else c.alpha ** 3 / (64.0 * c.sigma2 ** 2)
    else:
        cap_sc = 0.0
    return cap_k, cap_sc


def thmB_bound(c: Consts, k, h):
    """Thm B's bound, without its step conditions (see :func:`thmB`)."""
    h = np.asarray(h, dtype=float)
    q = c.alpha * h
    with np.errstate(divide="ignore"):
        horizon = np.minimum(float(k), np.where(q > 0, 1.0 / np.sqrt(np.where(q > 0, q, 1.0)),
                                                np.inf))
    return det_factor(k, q) * c.R2 / (2.0 * h) + 2.0 * c.sigmabar2 * h * horizon


def thmB(c: Consts, k, h):
    r"""``(bound, admissible)`` of Thm B at ``(k, h)`` (arrays in ``h``)."""
    h = np.atleast_1d(np.asarray(h, dtype=float))
    cap_k, cap_sc = _caps(c, k)
    base = (h <= 1.0 / (2.0 * c.L) * (1 + 1e-12)) & (c.alpha * h < 1.0)
    in_k = h <= cap_k * (1 + 1e-12)
    in_sc = (c.alpha > 0) & (h <= cap_sc * (1 + 1e-12))
    adm = base & (in_k | in_sc)
    return np.where(adm, thmB_bound(c, k, h), np.inf), adm


def thmB_cap(c: Consts, k) -> float:
    """Largest admissible step of Thm B at horizon ``k``."""
    cap_k, cap_sc = _caps(c, k)
    return min(1.0 / (2.0 * c.L), max(cap_k, cap_sc))


# ===========================================================================
#  FB-GVI (Diao et al. 2023)
# ===========================================================================
def diao_det_gap(c: Consts, N, eta):
    """Thm 5.2 (convex): ``W_0^2 / (2 N eta)``."""
    return c.W0sq / (2.0 * np.asarray(N, dtype=float) * np.asarray(eta, dtype=float))


def diao_det_w2(c: Consts, N, eta):
    """Thm 5.4 (SC): ``exp(-alpha N eta) W_0^2``."""
    return np.exp(-c.alpha * np.asarray(N, dtype=float) * np.asarray(eta, dtype=float)) * c.W0sq


def diao_det_gap_sc(c: Consts, N, eta):
    r"""From Lemma 5.1 with ``nu = pi``, ``sigma = 0`` (ours): ``2 eta (F(p_{k+1}) - F*) <=
    (1 - alpha eta) W_k^2 <= (1 - alpha eta)^{k+1} W_0^2`` gives
    ``F(p_N) - F* <= (1 - alpha eta)^N W_0^2 / (2 eta)``."""
    eta = np.asarray(eta, dtype=float)
    return (1.0 - c.alpha * eta) ** np.asarray(N, dtype=float) * c.W0sq / (2.0 * eta)


def _diao_c(c: Consts):
    return 24.0 * c.L ** 3 * c.lmax_Sigma_star


def diao_stoch_convex(c: Consts, N, eta, form: str = "proof"):
    r"""Thm 5.7 with batch ``m``: best-iterate bound (``form="proof"`` or ``"stated"``)."""
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    m = c.m or 1
    cc = _diao_c(c) / m
    if form == "stated":
        return 2.0 * c.W0sq / (N * eta) + 2.0 * cc * eta * c.W0sq + 12.0 * c.L * eta * c.d / m
    x = cc * eta ** 2                                     # S_N = sum_{k=1}^N e^{-k x}
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        S = np.where(x * N < 1e-12, float(N),
                     np.exp(-x) * (-np.expm1(-N * x)) / (-np.expm1(-x)))
        return c.W0sq / (2.0 * eta * S) + 6.0 * c.L * eta * c.d / m   # S = 0 (underflow): inf


def diao_stoch_sc(c: Consts, N, eta, form: str = "proof"):
    r"""Thm 5.8 with batch ``m`` (``E W_2^2(p_N)``, last iterate)."""
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    m = c.m or 1
    a = c.alpha
    if form == "stated":
        return np.exp(-a * N * eta / 2.0) * c.W0sq + 24.0 * c.L * eta * c.d / (a * m)
    geo = -np.expm1(-a * N * eta / 2.0) / -np.expm1(-a * eta / 2.0)
    return np.exp(-a * N * eta / 2.0) * c.W0sq + 12.0 * c.L * eta ** 2 * c.d / m * geo


def diao_cap(c: Consts) -> float:
    """Largest admissible stochastic step: ``1/(2 beta)``, and ``m alpha^2/(48 beta^3)`` if SC."""
    cap = 1.0 / (2.0 * c.L)
    if c.alpha > 0:
        cap = min(cap, (c.m or 1) * c.alpha ** 2 / (48.0 * c.L ** 3))
    return cap


# ===========================================================================
#  theory steps
# ===========================================================================
def _argmin_on(f, hi: float, lo_ratio: float = 1e-14, n: int = 4001):
    """Minimize a 1-d function of ``h`` on ``[hi * lo_ratio, hi]``: log grid + golden section."""
    hs = np.geomspace(hi * lo_ratio, hi, n)
    v = f(hs)
    j = int(np.argmin(v))
    if j in (0, n - 1):
        return float(hs[j]), float(v[j])
    a, b = math.log(hs[j - 1]), math.log(hs[j + 1])
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a)
    f1, f2 = float(f(np.array([math.exp(x1)]))[0]), float(f(np.array([math.exp(x2)]))[0])
    for _ in range(80):
        if f1 <= f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - g * (b - a)
            f1 = float(f(np.array([math.exp(x1)]))[0])
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (b - a)
            f2 = float(f(np.array([math.exp(x2)]))[0])
    x = 0.5 * (a + b)
    h = math.exp(x)
    vh = float(f(np.array([h]))[0])
    if vh > v[j]:
        return float(hs[j]), float(v[j])
    return h, vh


@dataclass
class TheoryStep:
    h: float            # the step to run
    bound: float        # the guarantee at that step (in ``metric``)
    metric: str         # "gap" (last iterate), "w2sq" (last iterate), "min_gap" (best iterate)
    source: str         # which statement
    note: str = ""      # e.g. "vacuous: bound minimized as h -> 0"
    cap: float = float("nan")


def bw_theory_step(c: Consts, K: int) -> TheoryStep:
    """Thm A step ``1/L`` (exact oracle) or the minimizer of Thm B's bound at horizon ``K``."""
    if c.m is None:
        h = 1.0 / c.L
        return TheoryStep(h, float(thmA_gap(c, K, h)), "gap", "Thm A (h = 1/L)", cap=h)
    cap = thmB_cap(c, K)
    if c.alpha == 0:
        #  closed form: argmin of 8R^2/(h(K+1)^2) + 2 sigma_bar^2 h K, clipped at the cap
        hstar = 2.0 * c.R / (math.sqrt(c.sigmabar2) * (K + 1) * math.sqrt(K))
        h = min(hstar, cap)
        b = float(thmB(c, K, h)[0][0])
    else:
        h, b = _argmin_on(lambda hs: thmB(c, K, hs)[0], cap)
    return TheoryStep(h, b, "gap", f"{THM_B} argmin", cap=cap)


def fb_theory_step(c: Consts, K: int) -> TheoryStep:
    """Diao et al.: ``1/L`` (exact) or the minimizer of Thm 5.7 / 5.8 (proof forms, batch m)."""
    if c.m is None:
        h = 1.0 / c.L
        if c.alpha > 0:
            return TheoryStep(h, float(diao_det_w2(c, K, h)), "w2sq",
                              "Diao Thm 5.4 (eta = 1/L)", cap=h)
        return TheoryStep(h, float(diao_det_gap(c, K, h)), "gap", "Diao Thm 5.2 (eta = 1/L)",
                          cap=h)
    cap = diao_cap(c)
    if c.alpha > 0:
        h, b = _argmin_on(lambda hs: diao_stoch_sc(c, K, hs), cap)
        note = ""
        if b >= c.W0sq * (1 - 1e-9):
            h, b, note = cap, float(diao_stoch_sc(c, K, cap)[0]), \
                "vacuous at this horizon (bound decreases as eta -> 0); run at the cap"
        return TheoryStep(h, b, "w2sq", "Diao Thm 5.8 (proof form, batch m) argmin", note,
                          cap=cap)
    h, b = _argmin_on(lambda hs: diao_stoch_convex(c, K, hs), cap)
    return TheoryStep(h, b, "min_gap", "Diao Thm 5.7 (proof form, batch m) argmin; best iterate",
                      cap=cap)


def bound_at(method: str, c: Consts, K: int, h: float) -> dict:
    r"""Every guarantee that applies to a run of ``method`` with step ``h`` for ``K`` iterations,
    as ``{metric: (bound, source)}``; inadmissible statements are omitted."""
    out = {}
    h = float(h)
    if method in ("bw-fista", "bw-fista-q0"):
        #  the q = 0 ablation is covered by the theorems with alpha = 0 (a smaller modulus
        #  remains valid)
        c2 = c if method == "bw-fista" else replace(c, alpha=0.0)
        if c.m is None:
            if thmA_admissible(c2, h):
                out["gap"] = (float(thmA_gap(c2, K, h)), "Thm A")
                if c2.alpha > 0:
                    out["lift_dist2"] = (float(thmA_dist(c2, K, h)), "Thm A")
        else:
            b, adm = thmB(c2, K, h)
            if adm[0]:
                out["gap"] = (float(b[0]), THM_B)
                if c2.alpha > 0:
                    out["lift_dist2"] = (2.0 / c2.alpha * float(b[0]), THM_B)
    else:
        if c.m is None:
            if h <= 1.0 / c.L * (1 + 1e-12):
                if c.alpha > 0:
                    out["w2sq"] = (float(diao_det_w2(c, K, h)), "Diao Thm 5.4")
                    out["gap"] = (float(diao_det_gap_sc(c, K, h)), "Diao Lemma 5.1 (derived)")
                else:
                    out["gap"] = (float(diao_det_gap(c, K, h)), "Diao Thm 5.2")
        elif h <= diao_cap(c) * (1 + 1e-12):
            if c.alpha > 0:
                out["w2sq"] = (float(diao_stoch_sc(c, K, h)[0]), "Diao Thm 5.8 (proof form)")
            else:
                out["min_gap"] = (float(diao_stoch_convex(c, K, h)[0]),
                                  "Diao Thm 5.7 (proof form; best iterate)")
    return out
