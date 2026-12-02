r"""Exact expectations of both methods on the quadratic problem (no Monte Carlo).

Every iterate ``A_k`` commutes with ``Q`` (``A_0 = s I``, and both updates map functions of
``Q`` to functions of ``Q`` because the oracle's Hessian is exactly ``Q``), so in the eigenbasis
``{q_i}`` of ``Q`` (eigenvalues ``a_i``) the problem splits into ``d`` scalar problems:

* the covariance factor ``al_{k,i}`` (an eigenvalue of ``A_k``) is deterministic;
* the mean coordinate ``bt_{k,i} = q_i^T (b_k - c)`` follows a linear recursion driven by the
  oracle noise ``h a_i al^Y_{k,i} Xbar_i``, ``Xbar ~ N(0, I/m)``, independent across ``i, k``.

Its mean, its variance and (for the momentum) its lag-one covariance follow exact recursions,
and with ``s_i = 1/a_i`` the eigenvalues of ``Sigma*``,

    E[F(mu_k)] - F* = sum_i a_i/2 (E bt^2) + 1/2 (x_i - log(1 + x_i)),  x_i = a_i al_i^2 - 1,
    Var F(mu_k)     = sum_i a_i^2/4 (2 v_i^2 + 4 mu_i^2 v_i)            (bt Gaussian),
    E W_2^2         = sum_i E bt_i^2 + (al_i - sqrt(s_i))^2               (commuting factors).

The recursions are vectorized over step sizes and carry the covariance factor as its **error**
``dl_{k,i} = al_{k,i} - sqrt(s_i)``.  The proximal / JKO update ``y = root(x)`` (positive root
of ``y^2 - x y - h = 0``) has the fixed point ``y* = sqrt(s_i)`` at ``x* = r_i y*``
(``r_i = 1 - h a_i``), and ``y^2 - x y = y*^2 - x* y*`` gives, without any cancellation,

    y - y* = (x - x*) y* / (y* + h / y).

The mean coordinates are already errors.  So the recursion keeps full relative precision down to
the underflow threshold, far below the ~1e-28 floor that float64 iterates (and a recursion on
``al`` itself) cannot cross: the theory checks of the exact oracle are then checks of the
algorithm in exact arithmetic.  (FB-GVI with ``h a_i > 1`` has a biased fixed point; that case,
outside the grids ``h <= 1/L``, falls back to direct subtraction.)

What does grow is the rounding along the run: ``r_i = 1 - h a_i`` is stored to ``eps/2`` and every
update rounds, so the relative error grows like ``K eps`` (FB-GVI, measured <= 6 K eps) and, as
the momentum integrates it twice, like ``K^2 eps`` (BW-FISTA, <= 0.3 K^2 eps): below 1e-9 up to
``K ~ 3000``, up to ~1e-6 at ``K = 1e5`` (``eps = 2^-52``; tests against 40/80-digit references in
``tests/test_vi_bench_exact_quadratic.py``).  The worst case is a step too small to move the
iterate, where the progress ``gap_0 - gap`` itself is below the resolution: at ``hL = 3.9e-15``
(Thm B's strongly convex step cap for the ``kappa = 1e4`` quadratic, ``m = 1``) the recursion
under-reports the progress by ~27%, ~6e-7 of the gap after 1e5 iterations; the float64 runs,
whose mean starts at ``b_0 = 0`` rather than at its error, are nearer there.
"""

from __future__ import annotations

import numpy as np

from .linalg import xm_log1p
from .weights import cp_step


def _root(x, H):
    """Positive root of ``y^2 - x y - H = 0`` without cancellation for ``x < 0``."""
    sq = np.sqrt(x * x + 4.0 * H)
    with np.errstate(divide="ignore", invalid="ignore"):     # the branch not taken may be 0/0
        return np.where(x >= 0, 0.5 * (x + sq), 2.0 * H / (sq - x))


def expected(problem, method: str, h, K: int, m: int | None, ks=None,
             alpha_mom: float | None = None) -> dict:
    r"""``E gap``, ``Var gap`` and ``E W2^2`` at the iterations ``ks`` (default ``[K]``) for every
    step in ``h``; arrays ``[len(ks), len(h)]``.  ``m=None`` is the exact oracle."""
    #  state per step (rows) and eigendirection (columns): mean, var = E bt, Var bt; dl = the
    #  error of al; *_p = the previous iterate; *Y = the extrapolated point (BW-FISTA)
    h = np.atleast_1d(np.asarray(h, dtype=float))
    ks = np.asarray([K] if ks is None else ks, dtype=int)
    a = problem.a                                      # [d] eigenvalues of Q
    s = problem.s_star                                 # [d] eigenvalues of Sigma*
    ct = problem.basis.T @ (np.zeros(problem.d) - problem.c)   # bt_0 (b_0 = 0)
    nh, d = len(h), len(a)
    inv_m = 0.0 if m is None else 1.0 / m
    H = h[:, None]
    r = 1.0 - H * a[None, :]                           # [nh, d]
    sq = np.sqrt(s)
    mean = np.broadcast_to(ct, (nh, d)).copy()
    var = np.zeros((nh, d))
    dl = np.broadcast_to(problem.init_scale - sq, (nh, d)).copy()   # al - sqrt(s)
    out_gap = np.full((len(ks), nh), np.nan)
    out_var = np.full((len(ks), nh), np.nan)
    out_w2 = np.full((len(ks), nh), np.nan)

    def store(j):
        Eb2 = mean * mean + var
        x = a * dl * (dl + 2.0 * sq)                   # a al^2 - 1, from the error
        out_gap[j] = (0.5 * a * Eb2).sum(1) + 0.5 * xm_log1p(x).sum(1)
        out_var[j] = (0.25 * a * a * (2.0 * var * var + 4.0 * mean * mean * var)).sum(1)
        out_w2[j] = (Eb2 + dl * dl).sum(1)

    def step_err(dY, x_sign):
        r"""Error of ``root(x)`` for ``x = x_sign * (sqrt(s) + dY)``, ``x* = x_sign sqrt(s)``."""
        y = _root(x_sign * (sq + dY), H)
        return x_sign * dY * sq / (sq + H / y), y

    jp = 0
    while jp < len(ks) and ks[jp] == 0:
        store(jp)
        jp += 1
    if method == "fb-gvi":
        biased = r < 0                                 # h a_i > 1: FB-GVI's JKO fixed point moves
        for k in range(K):
            al = sq + dl
            noise = H * H * a * a * al * al * inv_m
            mean = r * mean
            var = r * r * var + noise
            de, y = step_err(dl, np.abs(r))
            dl = np.where(biased, y - sq, de)
            while jp < len(ks) and ks[jp] == k + 1:
                store(jp)
                jp += 1
    elif method in ("bw-fista", "bw-fista-q0"):
        alpha = 0.0 if method == "bw-fista-q0" else (
            problem.alpha if alpha_mom is None else float(alpha_mom))
        q = alpha * h
        t = np.zeros(nh)
        mean_p = mean.copy()
        var_p = np.zeros((nh, d))
        cov = np.zeros((nh, d))                        # Cov(bt_k, bt_{k-1})
        dl_p = dl.copy()
        for k in range(K):
            beta, t = cp_step(t, q)
            B = beta[:, None]
            dY = dl + B * (dl - dl_p)                  # error of the extrapolated factor
            mY = mean + B * (mean - mean_p)
            vY = (1.0 + B) ** 2 * var - 2.0 * B * (1.0 + B) * cov + B * B * var_p
            cY = (1.0 + B) * var - B * cov             # Cov(bt^Y, bt_k)
            aY = sq + dY
            noise = H * H * a * a * aY * aY * inv_m
            dl_p = dl
            dl, _ = step_err(dY, r)                    # the lift's prox: fixed point sqrt(s)
            mean_p, mean = mean, r * mY
            var_p, cov, var = var, r * cY, r * r * vY + noise
            while jp < len(ks) and ks[jp] == k + 1:
                store(jp)
                jp += 1
    else:
        raise ValueError(f"unknown method {method!r}")
    return dict(k=ks, gap=out_gap, var_gap=out_var, w2sq=out_w2)
