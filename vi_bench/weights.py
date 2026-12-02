r"""Momentum weights of W-FISTA (the paper's algorithm; Chambolle & Pock 2016, Alg. 5), which
cover the convex (``q = 0``) and the strongly convex (``q = alpha h > 0``) case with one formula:

    t_0 = 0,   t_{k+1} = (1 - q t_k^2 + sqrt((1 - q t_k^2)^2 + 4 t_k^2)) / 2,
    beta_k = (t_k - 1)/t_{k+1} * (1 - q t_{k+1})/(1 - q),

``t_{k+1}`` being the positive root of ``t (t - 1) = (1 - q t) t_k^2``.  With ``q = 0`` they are
Beck & Teboulle's weights; ``beta_0 = -1`` multiplies ``T_0 - T_{-1} = 0`` and ``beta_1 = 0``,
so the first two steps are plain proximal-gradient steps.
"""

from __future__ import annotations

import numpy as np


def cp_step(t, q):
    r"""One update ``t_k -> (beta_k, t_{k+1})``; ``t`` and ``q`` broadcast (per-run arrays)."""
    t = np.asarray(t, dtype=float)
    q = np.asarray(q, dtype=float)
    a1 = 1.0 - q * t * t
    t_next = 0.5 * (a1 + np.sqrt(a1 * a1 + 4.0 * t * t))
    beta = (t - 1.0) / t_next * (1.0 - q * t_next) / (1.0 - q)
    return beta, t_next


def cp_weights(q, n_iters: int):
    r"""``(t, beta)`` with ``t = [t_0, ..., t_{n_iters}]`` and ``beta = [beta_0, ...,
    beta_{n_iters-1}]`` along the first axis; an array ``q`` gives one sequence per entry
    (the trailing axes)."""
    q = np.asarray(q, dtype=float)
    if np.any(q < 0.0) or np.any(q >= 1.0):
        raise ValueError("the weights need 0 <= q < 1")
    t = np.zeros((n_iters + 1,) + q.shape)
    beta = np.zeros((n_iters,) + q.shape)
    for k in range(n_iters):
        beta[k], t[k + 1] = cp_step(t[k], q)
    return t, beta


def bt_weights(n_iters: int):
    """Beck--Teboulle's weights from ``t_0 = 0`` (reference for the ``q = 0`` reduction)."""
    t = [0.0]
    beta = []
    for _ in range(n_iters):
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t[-1] ** 2))
        beta.append((t[-1] - 1.0) / tn)
        t.append(tn)
    return np.array(t), np.array(beta)
