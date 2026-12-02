r"""Batched BW-FISTA and FB-GVI.

One call runs ``R`` independent runs of exactly ``K`` iterations from ``mu_0``, each with its
own step ``h_r`` (and, for BW-FISTA, its own ``q_r = alpha h_r`` and momentum sequence).  The
stochastic oracle draws, at every iteration, one batch per *seed*; runs that share a seed
share the draws (common random numbers across step sizes).

BW-FISTA (the paper's W-FISTA on the Bures–Wasserstein lift)::

    t_{k+1}, beta_k from q = alpha h                     (weights.cp_step)
    (b^Y, A^Y) = (b_k, A_k) + beta_k ((b_k, A_k) - (b_{k-1}, A_{k-1}))
    (p, M)     = oracle at N(b^Y, A^Y A^Y^T)             (exact or Monte Carlo)
    b_{k+1}    = b^Y - h p
    A_{k+1}    = prox_{h(-log det)}(A^Y - h M A^Y)        (linalg.entropy_prox)

FB-GVI (Diao et al. 2023, Algorithm 1; the oracle is queried at the current iterate)::

    (p, M)          = oracle at N(m_k, Sigma_k)
    m_{k+1}         = m_k - h p
    Sigma_{k+1/2}   = (I - h M) Sigma_k (I - h M)
    Sigma_{k+1}     = JKO_h(Sigma_{k+1/2})                (linalg.jko_entropy_factor)

FB-GVI is stored through ``A = Sigma^{1/2}`` so that both methods are evaluated by the same
gap and distance functions.  A run whose state stops being finite, or exceeds ``cap`` in
modulus, is frozen and reported as diverged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import linalg as LA
from .weights import cp_step

METHODS = ("bw-fista", "fb-gvi", "bw-fista-q0")


@dataclass
class RunResult:
    b: np.ndarray                 # [R, d]   last iterate
    A: np.ndarray                 # [R, d, d]
    alive: np.ndarray             # [R] bool
    iters: np.ndarray             # [R] iterations actually performed
    track_k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    track_gap: np.ndarray | None = None      # [len(track_k), R]
    oracle_calls: int = 0         # oracle evaluations per run (= K for both methods)


def momentum_alpha(problem, method: str, alpha_override: float | None = None) -> float:
    """The modulus the momentum weights use: ``problem.alpha`` (BW-FISTA), ``0`` (q0 ablation)."""
    if method == "bw-fista-q0":
        return 0.0
    return problem.alpha if alpha_override is None else float(alpha_override)


def run(problem, method: str, h, K: int, *, oracle: str = "det", m: int | None = None,
        gens=None, seed_index=None, alpha_mom: float | None = None, track_k=None,
        cap: float = 1e8) -> RunResult:
    r"""Run ``R = len(h)`` fresh runs of ``K`` iterations of ``method`` from ``mu_0``.

    ``oracle="det"`` uses ``problem.oracle_exact``; ``oracle="stoch"`` uses
    ``problem.oracle_mc`` with batch ``m`` and one generator per seed (``gens[s]``); run ``r``
    uses seed ``seed_index[r]``.  ``track_k`` (sorted iteration numbers in ``[0, K]``) records
    the gap along the way.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    h = np.atleast_1d(np.asarray(h, dtype=float))
    R, d = h.shape[0], problem.d
    if np.any(h <= 0):
        raise ValueError("steps must be positive")
    stoch = oracle == "stoch"
    if stoch:
        if m is None or gens is None or seed_index is None:
            raise ValueError("stochastic runs need m, gens and seed_index")
        seed_index = np.asarray(seed_index, dtype=int)
        if seed_index.shape != (R,):
            raise ValueError("seed_index must have one entry per run")
    elif oracle != "det":
        raise ValueError(f"unknown oracle {oracle!r}")

    b, A = problem.init_state(R)
    alive = np.ones(R, dtype=bool)
    iters = np.zeros(R, dtype=int)
    track_k = np.asarray([] if track_k is None else track_k, dtype=int)
    track_gap = np.full((len(track_k), R), np.nan) if len(track_k) else None
    tp = 0
    eye = np.eye(d)

    def record(k):
        nonlocal tp
        while tp < len(track_k) and track_k[tp] == k:
            g = np.full(R, np.inf)
            if np.any(alive):
                g[alive] = problem.gap(b[alive], A[alive])
            track_gap[tp] = g
            tp += 1

    def get_oracle(bq, Aq):
        if not stoch:
            return problem.oracle_exact(bq, Aq)
        draws = np.stack([problem.draw(g, m) for g in gens])
        return problem.oracle_mc(bq, Aq, draws[seed_index])

    hv, hm = h[:, None], h[:, None, None]
    record(0)
    if method in ("bw-fista", "bw-fista-q0"):
        q = momentum_alpha(problem, method, alpha_mom) * h
        if np.any(q >= 1.0):
            raise ValueError("BW-FISTA needs q = alpha h < 1")
        t = np.zeros(R)
        bp, Ap = b.copy(), A.copy()
        for k in range(K):
            beta, t = cp_step(t, q)
            bY = b + beta[:, None] * (b - bp)
            AY = A + beta[:, None, None] * (A - Ap)
            p, M = get_oracle(bY, AY)
            bZ = bY - hv * p
            AZ = AY - hm * (M @ AY)
            ok = alive & LA.finite_rows(bZ, AZ, cap=cap)
            A_new, _ = LA.entropy_prox(np.where(ok[:, None, None], AZ, eye), h)
            ok &= LA.finite_rows(A_new, cap=cap)
            bp = np.where(ok[:, None], b, bp)
            Ap = np.where(ok[:, None, None], A, Ap)
            b = np.where(ok[:, None], bZ, b)
            A = np.where(ok[:, None, None], A_new, A)
            iters += ok
            alive = ok
            record(k + 1)
    else:  # fb-gvi
        for k in range(K):
            p, M = get_oracle(b, A)
            bn = b - hv * p
            B = (eye - hm * M) @ A                    # Sigma_{k+1/2} = B B^T
            ok = alive & LA.finite_rows(bn, B, cap=cap)
            A_new, _ = LA.jko_entropy_factor(np.where(ok[:, None, None], B, eye), h)
            ok &= LA.finite_rows(A_new, cap=cap)
            b = np.where(ok[:, None], bn, b)
            A = np.where(ok[:, None, None], A_new, A)
            iters += ok
            alive = ok
            record(k + 1)
    return RunResult(b=b, A=A, alive=alive, iters=iters, track_k=track_k,
                     track_gap=track_gap, oracle_calls=K)


def evaluate(problem, res: RunResult) -> dict:
    """Last-iterate metrics; diverged runs get ``+inf``."""
    R = res.b.shape[0]
    gap = np.full(R, np.inf)
    w2 = np.full(R, np.inf)
    lift = np.full(R, np.inf)
    a = res.alive
    if np.any(a):
        gap[a] = problem.gap(res.b[a], res.A[a])
        w2[a] = problem.w2sq(res.b[a], res.A[a])
        lift[a] = problem.lift_dist2(res.b[a], res.A[a])
    out = dict(gap=gap, w2sq=w2, lift_dist2=lift, diverged=~a)
    if res.track_gap is not None:
        #  min over the tracked iterations k >= 1 (Diao et al. Thm 5.7 is over {1, ..., N});
        #  a min over a subset of iterations is >= the min over all of them, so a check of
        #  this quantity against a best-iterate bound is conservative
        sel = res.track_k >= 1
        out["min_tracked_gap"] = (np.min(res.track_gap[sel], axis=0) if np.any(sel)
                                  else np.full(R, np.nan))
    return out
