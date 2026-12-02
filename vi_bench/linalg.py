r"""Batched linear algebra for Gaussian VI in the transport-map lift.

Every function acts on a stack of runs: vectors are ``[R, d]``, matrices ``[R, d, d]``,
per-run scalars ``[R]``.  A Gaussian ``N(b, A A^T)`` is stored by its lift coordinates
``(b, A)`` with ``A`` symmetric; BW-FISTA's iterates have ``A`` symmetric positive definite
(the output of the entropy prox), FB-GVI's are stored as ``A = Sigma^{1/2}``.

Two quantities are computed in a form that avoids the cancellation of ``F(mu) - F*``:

* :func:`xm_log1p` evaluates ``x - log(1 + x)`` to full relative accuracy for small ``x``;
* :func:`bures_sq` evaluates the Bures distance as ``min_U ||A - A_* U||_F^2`` at the polar
  factor ``U``, so it is a sum of squares of small numbers rather than a difference of traces.
"""

from __future__ import annotations

import numpy as np


def sym(M: np.ndarray) -> np.ndarray:
    """Symmetric part ``(M + M^T)/2`` over the last two axes."""
    return 0.5 * (M + np.swapaxes(M, -1, -2))


def from_eig(U: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``U diag(w) U^T``, batched."""
    return (U * w[..., None, :]) @ np.swapaxes(U, -1, -2)


def sqrtm_psd(S: np.ndarray) -> np.ndarray:
    """Symmetric PSD square root (negative eigenvalues from rounding are clipped)."""
    w, U = np.linalg.eigh(sym(S))
    return from_eig(U, np.sqrt(np.clip(w, 0.0, None)))


def _col(h, like: np.ndarray) -> np.ndarray:
    """Per-run scalar ``h`` (float or ``[R]``) as a column broadcastable against ``[R, d]``."""
    h = np.asarray(h, dtype=float)
    return h[..., None] if h.ndim else h


def entropy_prox(A_Z: np.ndarray, h) -> tuple[np.ndarray, np.ndarray]:
    r"""Backward step of BW-FISTA: the proximal map of ``h * (-log det)`` on symmetric
    matrices, evaluated at ``A_Z`` (which need not be symmetric: its skew part is orthogonal
    to the symmetric matrices, so the prox only sees ``H = sym(A_Z)``).

    With ``H = U diag(e) U^T``, ``A_+ = U diag(a) U^T``, ``a = (e + sqrt(e^2 + 4h))/2``: the
    positive root of ``a^2 - e a - h = 0``, i.e. ``a - h/a = e`` (stationarity of
    ``-h log a + (a - e)^2/2``).  Returns ``(A_+, a)``; ``a > 0`` always.
    """
    e, U = np.linalg.eigh(sym(A_Z))
    hc = _col(h, e)
    a = 0.5 * (e + np.sqrt(e * e + 4.0 * hc))
    #  for e << 0 the formula cancels; use a = 2h / (sqrt(e^2 + 4h) - e) instead
    neg = e < 0.0
    if np.any(neg):
        with np.errstate(divide="ignore"):         # x / 0 only where e >= 0: not selected
            alt = 2.0 * hc / (np.sqrt(e * e + 4.0 * hc) - e)
        a = np.where(neg, alt, a)
    return from_eig(U, a), a


def jko_entropy(Sigma_half: np.ndarray, h) -> tuple[np.ndarray, np.ndarray]:
    r"""Backward (JKO) step of FB-GVI (Diao et al. 2023, eq. (21)) on the covariance:

        Sigma_+ = (Sigma_half + 2h I + [Sigma_half (Sigma_half + 4h I)]^{1/2}) / 2,

    evaluated in the eigenbasis of ``Sigma_half``: ``l_+ = (sqrt(l) + sqrt(l + 4h))^2 / 4``,
    i.e. ``sqrt(l_+) - h / sqrt(l_+) = sqrt(l)``.  Returns ``(Sigma_+^{1/2}, sqrt(l_+))``.
    """
    lam, U = np.linalg.eigh(sym(Sigma_half))
    lam = np.clip(lam, 0.0, None)
    hc = _col(h, lam)
    r = 0.5 * (np.sqrt(lam) + np.sqrt(lam + 4.0 * hc))          # sqrt(l_+)
    return from_eig(U, r), r


def jko_entropy_factor(B: np.ndarray, h) -> tuple[np.ndarray, np.ndarray]:
    r"""The JKO step of :func:`jko_entropy` for ``Sigma_half = B B^T``, from the SVD of ``B``.

    ``sqrt(eig(Sigma_half))`` are the singular values of ``B``, which the SVD returns with
    *absolute* accuracy ``eps ||B||``; taking square roots of the eigenvalues of ``B B^T``
    instead has accuracy ``sqrt(eps) ||B||`` for the small ones -- e.g. at ``h = 1/L`` on a
    quadratic, where ``I - h Q`` is singular, the two differ by ``~1e-8``.  Returns
    ``(Sigma_+^{1/2}, sqrt(l_+))``.
    """
    U, s, _ = np.linalg.svd(B)
    hc = _col(h, s)
    r = 0.5 * (s + np.sqrt(s * s + 4.0 * hc))
    return from_eig(U, r), r


def xm_log1p(x: np.ndarray) -> np.ndarray:
    r"""``x - log(1 + x)`` for ``x > -1``, accurate to relative ``~1e-16`` also for tiny ``x``
    (where the direct formula loses ``log10(1/|x|)`` digits)."""
    x = np.asarray(x, dtype=float)
    shape = x.shape
    x = x.reshape(-1)
    out = x - np.log1p(x)
    small = np.abs(x) < 0.1
    if np.any(small):
        #  sum_{j>=2} (-1)^j x^j / j by Horner, 40 terms: truncation < 0.1^39 relative
        xs = x[small]
        s = np.zeros_like(xs)
        for j in range(41, 1, -1):
            s = s * xs + (1.0 if j % 2 == 0 else -1.0) / j
        out[small] = s * xs * xs
    return out.reshape(shape)


def logdet_ratio_term(N: np.ndarray) -> np.ndarray:
    r"""``sum_i (x_i - log(1 + x_i))`` over the eigenvalues ``x_i`` of the symmetric matrix
    ``N``; this is ``tr(S) - d - log det(S)`` for ``S = I + N``, computed without cancellation."""
    x = np.linalg.eigvalsh(sym(N))
    return xm_log1p(x).sum(-1)


def bures_sq(A: np.ndarray, Astar: np.ndarray) -> np.ndarray:
    r"""Squared Bures distance between ``A A^T`` and ``Astar Astar^T`` for *symmetric*
    ``A``, ``Astar`` (any symmetric square roots), as a sum of squares:

        B^2 = min_{U orthogonal} ||A - Astar U||_F^2,   U = W P^T  where  A Astar = P D W^T,

    the maximizer of ``tr(A Astar U)`` (Bhatia, Jain & Lim 2019).  Near the optimum the
    residual ``A - Astar U`` is small and is computed directly, so ``B^2`` keeps its relative
    accuracy down to ``~1e-30`` instead of flooring at ``1e-16 tr(Sigma)``.
    """
    M = A @ Astar
    P, _, Wt = np.linalg.svd(M)
    U = np.swapaxes(Wt, -1, -2) @ np.swapaxes(P, -1, -2)
    Rm = A - Astar @ U
    return (Rm * Rm).sum(axis=(-2, -1))


def bures_sq_naive(S1: np.ndarray, S2: np.ndarray) -> np.ndarray:
    """``tr S1 + tr S2 - 2 tr (S2^{1/2} S1 S2^{1/2})^{1/2}`` -- reference only."""
    r2 = sqrtm_psd(S2)
    cross = sqrtm_psd(r2 @ S1 @ r2)
    return (np.trace(S1, axis1=-2, axis2=-1) + np.trace(S2, axis1=-2, axis2=-1)
            - 2.0 * np.trace(cross, axis1=-2, axis2=-1))


def finite_rows(*arrays: np.ndarray, cap: float = 1e8) -> np.ndarray:
    """``[R]`` mask of runs whose entries are all finite and below ``cap`` in modulus."""
    ok = None
    for x in arrays:
        flat = np.abs(x.reshape(x.shape[0], -1))
        with np.errstate(invalid="ignore"):
            m = flat.max(axis=1) <= cap          # NaN and inf compare False
        ok = m if ok is None else (ok & m)
    return ok
