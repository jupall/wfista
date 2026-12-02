r"""The two variational-inference problems of the benchmark.

Both minimize the free energy over Gaussians ``mu = N(b, A A^T)``,

    F(mu) = E_mu[V] - Ent(mu),   Ent(N(b, Sigma)) = 1/2 log det Sigma + d/2 log(2 pi e),

and expose the same interface (all batched over runs, ``b: [R, d]``, ``A: [R, d, d]``):

``oracle_exact(b, A)``        ``(E grad V, E hess V)`` under ``N(b, A A^T)``
``draw(gen, m)``              the randomness of one Monte Carlo oracle call of batch ``m``
``oracle_mc(b, A, draws)``    the Hessian Monte Carlo oracle: averages of ``grad V`` and
                              ``hess V`` at ``Y_r = b + A X_r``, ``X_r ~ N(0, I)``, ``r <= m``
``gap(b, A)``                 ``F(mu) - F(mu*)``, evaluated without the cancellation of
                              ``F(mu) - F*`` (accurate to ~1e-16 relative of the deviation)
``w2sq(b, A)``                ``W_2^2(mu, mu*)``, also cancellation-free
``lift_dist2(b, A)``          ``||b - b*||^2 + ||A - A*||_F^2``, the lift distance the theorems use
``facts()``                   the constants the theory needs (``L``, ``alpha``, ``R``, ...)

(a) :class:`QuadraticProblem` -- strongly convex, everything closed form.
(b) :class:`LogisticProblem`  -- Bayesian logistic regression with a flat (Lebesgue) prior on
    Diao et al. (2023)'s data, one feature drawn with standard deviation ``s``
    (``feature_scale``); convex only (``alpha = 0``); one-dimensional quadrature.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit

from . import linalg as LA
from .weights import cp_step

LOG2PI = math.log(2.0 * math.pi)


def softplus(x):
    return np.logaddexp(0.0, x)


# ===========================================================================
#  shared helpers
# ===========================================================================
class _Base:
    name = "base"
    d: int
    L: float
    alpha: float
    b_star: np.ndarray
    A_star: np.ndarray
    init_scale: float = 1.0

    # -- initial point mu_0 = N(0, s^2 I): T_0 = s Id ----------------------
    def init_state(self, R: int):
        b = np.zeros((R, self.d))
        A = np.broadcast_to(self.init_scale * np.eye(self.d), (R, self.d, self.d)).copy()
        return b, A

    def lift_dist2(self, b, A):
        db = b - self.b_star
        D = A - self.A_star
        return (db * db).sum(-1) + (D * D).sum(axis=(-2, -1))

    def w2sq(self, b, A):
        db = b - self.b_star
        As = np.broadcast_to(self.A_star, A.shape)
        return (db * db).sum(-1) + LA.bures_sq(LA.sym(A), As)

    def bw_hessian_spectrum(self, eps: float = 1e-4) -> np.ndarray:
        r"""Eigenvalues (ascending) of the Bures–Wasserstein Hessian of ``F`` at ``mu*``.

        Tangent vectors at ``mu* = N(b*, A* A*)`` are the affine maps ``x -> db + S (x - b*)``,
        ``S`` symmetric; in lift coordinates ``(b, A)`` they are ``(db, S A*)``, the straight
        lines through ``(b*, A*)`` are geodesics, and the metric is ``|db|^2 + ||S A*||_F^2``.
        The Hessian of the lifted objective ``E V(b + A Z) - log det A`` along them is formed
        by central differences of its exact gradient ``(E grad V, E[hess V] A - A^{-T})``
        (Stein), and the spectrum is that of the pencil (Hessian, metric).  For a Gaussian
        target with precision eigenvalues ``l_i`` it is ``{l_i} U {l_i + l_j}``, so
        ``L / lambda_min = kappa``.  Cached."""
        if getattr(self, "_bw_spec", None) is not None:
            return self._bw_spec
        from scipy.linalg import eigh
        d, bs, As = self.d, self.b_star, self.A_star

        def grad(b, A):
            p, M = self.oracle_exact(b[None], A[None])
            return p[0], M[0] @ A - np.linalg.inv(A).T

        dirs = [(np.eye(d)[i], np.zeros((d, d))) for i in range(d)]
        for i in range(d):
            for j in range(i, d):
                S = np.zeros((d, d))
                S[i, j] = S[j, i] = 1.0 if i == j else 2.0 ** -0.5
                dirs.append((np.zeros(d), S @ As))
        ip = lambda u, v: float(u[0] @ v[0] + np.sum(u[1] * v[1]))
        G = np.array([[ip(u, v) for v in dirs] for u in dirs])
        H = np.zeros_like(G)
        for col, (db, dA) in enumerate(dirs):
            gp, gm = grad(bs + eps * db, As + eps * dA), grad(bs - eps * db, As - eps * dA)
            dg = ((gp[0] - gm[0]) / (2 * eps), (gp[1] - gm[1]) / (2 * eps))
            H[:, col] = [ip(u, dg) for u in dirs]
        self._bw_spec = eigh(0.5 * (H + H.T), G, eigvals_only=True)
        return self._bw_spec

    def _common_facts(self) -> dict:
        b0, A0 = self.init_state(1)
        Sig = self.A_star @ self.A_star
        ev = np.linalg.eigvalsh(Sig)
        R2 = float(self.lift_dist2(b0, A0)[0])
        return dict(
            name=self.name, d=self.d, L=self.L, alpha=self.alpha,
            kappa=(self.L / self.alpha) if self.alpha > 0 else float("inf"),
            R2=R2, R=math.sqrt(R2), W0sq=float(self.w2sq(b0, A0)[0]),
            tr_Sigma_star=float(np.trace(Sig)), lmax_Sigma_star=float(ev.max()),
            lmin_Sigma_star=float(ev.min()), b_star_sq=float(self.b_star @ self.b_star),
            zeta_star=float(np.linalg.norm(self.A_star)),      # ||A*||_F = zeta(T*)
            zeta_id=float(np.linalg.norm(A0[0])),              # ||A_0||_F = zeta(T_0)
            gap0=float(self.gap(b0, A0)[0]), init_scale=self.init_scale,
        )


# ===========================================================================
#  (a) quadratic potential: strongly convex, closed form
# ===========================================================================
NORMALIZATIONS = ("unit_alpha", "fixed_L")


class QuadraticProblem(_Base):
    r"""``V(x) = 1/2 (x - c)^T Q (x - c)`` with geometrically spaced eigenvalues of ``Q`` in a
    random orthonormal basis (``basis_seed``), ``c = center * 1``, ``kappa(Q) = kappa``.

    ``normalization`` fixes the scale (the problem is otherwise the same up to ``x -> t x``):

    ``"unit_alpha"``  ``spec(Q) = [1, kappa]``: ``alpha = 1``, ``L = kappa``,
                      ``spec(Sigma*) = [1/kappa, 1]``.
    ``"fixed_L"``     ``spec(Q) = [1/kappa, 1]``: ``L = 1``, ``alpha = 1/kappa``,
                      ``spec(Sigma*) = [1, kappa]`` -- the paper's normalization, where a poor
                      condition number shows up as a large initial distance from
                      ``mu_0 = N(0, I)`` rather than a large ``L``.

    The class defaults are the tests' small instance; the paper's is ``kappa = 1e4``,
    ``center = 0.3``, ``"fixed_L"`` (the CLI defaults).

    ``fixed_L`` with ``(center, init_scale)`` is the image under ``x -> sqrt(kappa) x`` of
    ``unit_alpha`` with ``(center, init_scale) / sqrt(kappa)``; both methods are equivariant under
    that map at fixed ``h L``, so the two give the same runs.

    The lift of ``E_mu[V]`` is ``1/2 (b-c)^T Q (b-c) + 1/2 tr(A^T Q A)``, whose Hessian applies
    ``Q`` to ``b`` and to every column of ``A``: ``alpha = lambda_min(Q)``, ``L = lambda_max(Q)``
    exactly.  ``mu* = N(c, Q^{-1})``, ``F* = 1/2 log det Q - d/2 log(2 pi)`` and the gap is
    ``KL(mu || mu*)``.
    """

    name = "quadratic"

    def __init__(self, d: int = 8, kappa: float = 30.0, center: float = 0.5,
                 basis_seed: int = 0, init_scale: float = 1.0,
                 normalization: str = "unit_alpha"):
        if d < 1 or kappa < 1.0:
            raise ValueError("need d >= 1 and kappa >= 1")
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
        self.d, self.kappa_in, self.center = int(d), float(kappa), float(center)
        self.basis_seed, self.init_scale = int(basis_seed), float(init_scale)
        self.normalization = normalization
        s = np.geomspace(1.0 / kappa, 1.0, d)
        if normalization == "fixed_L":
            s = s * kappa                                  # spec(Sigma*) = [1, kappa], L = 1
        Qo, _ = np.linalg.qr(np.random.default_rng(basis_seed).normal(size=(d, d)))
        self.basis = Qo
        self.a = 1.0 / s                                   # eigenvalues of Q
        self.s_star = s                                    # eigenvalues of Sigma*
        self.Q = LA.sym((Qo * self.a) @ Qo.T)
        self.c = center * np.ones(d)
        self.L = float(self.a.max())
        self.alpha = float(self.a.min())
        self.b_star = self.c.copy()
        self.A_star = LA.sym((Qo * np.sqrt(s)) @ Qo.T)
        self.Sigma_star = LA.sym((Qo * s) @ Qo.T)
        self.F_star = 0.5 * float(np.log(self.a).sum()) - 0.5 * d * LOG2PI

    # -- pointwise --------------------------------------------------------
    def value(self, Y):
        z = Y - self.c
        return 0.5 * np.einsum("...i,ij,...j->...", z, self.Q, z)

    def grad(self, Y):
        return (Y - self.c) @ self.Q

    def hess(self, Y):
        return np.broadcast_to(self.Q, Y.shape[:-1] + (self.d, self.d))

    # -- oracles ------------------------------------------------------------
    def oracle_exact(self, b, A):
        p = (b - self.c) @ self.Q
        return p, np.broadcast_to(self.Q, A.shape).copy()

    def draw(self, gen: np.random.Generator, m: int):
        r"""A batch of ``m`` standard normal draws enters the oracle only through its mean
        (``grad V`` is affine, ``hess V`` constant), which is ``N(0, I/m)``: drawn directly."""
        return gen.standard_normal(self.d) / math.sqrt(m)

    def oracle_mc(self, b, A, xbar):
        """``p = Q (b - c + A xbar)``, ``M = Q`` (the Hessian part is exact)."""
        y = b - self.c + np.einsum("rij,rj->ri", A, xbar)
        return y @ self.Q, np.broadcast_to(self.Q, A.shape).copy()

    def oracle_from_samples(self, b, A, X):
        """The literal Hessian Monte Carlo oracle from samples ``X: [R, m, d]`` (tests only)."""
        Y = b[:, None, :] + X @ np.swapaxes(A, 1, 2)
        return self.grad(Y).mean(1), self.hess(Y).mean(1)

    # -- objective --------------------------------------------------------
    def free_energy(self, b, A):
        """``F`` itself (for reporting; gaps use :meth:`gap`)."""
        S = A @ np.swapaxes(A, -1, -2)
        z = b - self.c
        EV = 0.5 * (np.einsum("ri,ij,rj->r", z, self.Q, z)
                    + np.einsum("ij,rji->r", self.Q, S))
        ld = np.linalg.slogdet(S)[1]
        return EV - 0.5 * ld - 0.5 * self.d * (1.0 + LOG2PI)

    def gap(self, b, A):
        r"""``KL(N(b, A^2) || N(c, Q^{-1})) = 1/2 dz^T Q dz + 1/2 sum_i (x_i - log(1 + x_i))``
        with ``x_i`` the eigenvalues of ``A Q A - I = A Q D + D Q A*``, ``D = A - A*`` (since
        ``A* Q A* = I``).  ``A`` must be symmetric (it is, for both methods' iterates)."""
        z = b - self.c
        mean_part = 0.5 * np.einsum("ri,ij,rj->r", z, self.Q, z)
        D = A - self.A_star
        N = A @ self.Q @ D + D @ self.Q @ self.A_star
        x = np.linalg.eigvalsh(LA.sym(N))
        with np.errstate(divide="ignore", invalid="ignore"):
            cov_part = 0.5 * LA.xm_log1p(x).sum(-1)
        out = mean_part + cov_part
        return np.where(np.isfinite(out), out, np.inf)

    def facts(self) -> dict:
        f = self._common_facts()
        f.update(kappa_in=self.kappa_in, center=self.center, basis_seed=self.basis_seed,
                 normalization=self.normalization, F_star=self.F_star,
                 #  sharp oracle constant: only the mean is noisy, E||Q A xbar||^2 =
                 #  tr(A Q^2 A)/m <= L^2 ||A||_F^2 / m  (the Hessian part is exact)
                 sigma_b2_sharp_unit=self.L ** 2)
        return f


# ===========================================================================
#  (b) logistic regression with a flat prior (Diao et al. 2023 instance)
# ===========================================================================
def diao_logistic_data(seed: int, d: int = 10, n: int = 20, feature_scale: float = 1.0,
                       scaled_feature: int = -1):
    r"""Diao et al.'s ``LogisticRegressionExperiment`` data, drawn from ``default_rng(seed)`` in
    their order: ``theta_true``, ``X``, then the labels.

    ``feature_scale = s`` draws feature ``scaled_feature`` with standard deviation ``s``, i.e.
    the features from ``N(0, diag(1, .., s^2, .., 1))``, before the normalization
    ``lambda_max(X^T X) = 1`` and before the labels: the feature scaling of
    :class:`LogisticProblem`.  The draws are those of ``s = 1`` with that column multiplied by
    ``s``, so ``s = 1`` returns Diao's arrays."""
    rng = np.random.default_rng(seed)
    theta_true = rng.multivariate_normal(np.zeros(d), np.eye(d))
    X = rng.multivariate_normal(np.zeros(d), np.eye(d), size=n)
    if feature_scale != 1.0:
        X[:, scaled_feature] *= feature_scale
    X = X / np.sqrt(np.linalg.eigvalsh(X.T @ X).max())
    Y = (rng.random(n) < expit(X @ theta_true)).astype(float)
    return X, Y, theta_true


@dataclass
class SeparabilityCertificate:
    separable: bool
    rank: int
    recession_value: float     # max 1^T Phi theta  s.t. Phi theta >= 0, |theta|_inf <= 1
    gordan_value: float        # max s  s.t. Phi^T lam = 0, lam >= s, sum lam = 1
    status: str = ""

    def as_dict(self):
        return dict(separable=self.separable, rank=self.rank,
                    recession_value=self.recession_value, gordan_value=self.gordan_value)


def separability_certificate(Phi: np.ndarray, tol: float = 1e-9) -> SeparabilityCertificate:
    r"""Linear programming certificate that the flat-prior logistic problem has a minimizer.

    ``V(theta) = sum_i softplus(-phi_i^T theta)`` is coercive iff the recession cone
    ``{theta : Phi theta >= 0}`` is ``{0}``.  Two LPs decide it:

    * primal: ``max 1^T Phi theta`` over ``Phi theta >= 0``, ``|theta|_inf <= 1``; its value is
      ``0`` iff every recession direction has ``Phi theta = 0`` (then ``theta = 0`` when
      ``rank Phi = d``), and positive iff the data are (weakly) linearly separable;
    * Gordan dual: ``max s`` over ``Phi^T lam = 0``, ``lam_i >= s``, ``sum lam = 1``; positive iff
      ``0`` is a strictly positive combination of the ``phi_i``.

    The problem is accepted iff ``rank Phi = d``, the primal value is ``0`` and the dual value is
    positive (the two must agree; disagreement raises).
    """
    n, d = Phi.shape
    rank = int(np.linalg.matrix_rank(Phi))
    res = linprog(c=-Phi.sum(0), A_ub=-Phi, b_ub=np.zeros(n), bounds=[(-1, 1)] * d,
                  method="highs")
    prim = -float(res.fun) if res.status == 0 else float("nan")
    # Gordan: variables (lam_1..lam_n, s); maximize s
    c = np.zeros(n + 1)
    c[-1] = -1.0
    A_eq = np.zeros((d + 1, n + 1))
    A_eq[:d, :n] = Phi.T
    A_eq[d, :n] = 1.0
    b_eq = np.zeros(d + 1)
    b_eq[d] = 1.0
    A_ub = np.zeros((n, n + 1))
    A_ub[:, :n] = -np.eye(n)
    A_ub[:, n] = 1.0                       # s - lam_i <= 0
    res2 = linprog(c=c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=A_eq, b_eq=b_eq,
                   bounds=[(0, None)] * n + [(None, None)], method="highs")
    dual = -float(res2.fun) if res2.status == 0 else float("-inf")
    separable = not (rank == d and prim <= tol and dual > tol)
    if rank == d and ((prim <= tol) != (dual > tol)):
        raise RuntimeError(f"separability LPs disagree: primal {prim:.3e}, dual {dual:.3e}")
    return SeparabilityCertificate(separable, rank, prim, dual)


def gauss_rule(panels: int, order: int, halfwidth: float):
    r"""Composite Gauss--Legendre rule for ``E[g(Z)]``, ``Z ~ N(0, 1)``, on
    ``[-halfwidth, halfwidth]``, renormalized to sum to 1.  The logistic integrands vary on a
    unit scale in ``u = mu + s z``, so the rule resolves marginal standard deviations up to about
    ``panels / 6``; :class:`LogisticProblem` refines it on demand."""
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(-halfwidth, halfwidth, panels + 1)
    lo, hi = edges[:-1, None], edges[1:, None]
    z = (0.5 * (hi - lo) * x + 0.5 * (hi + lo)).ravel()
    wt = (0.5 * (hi - lo) * w * np.exp(-0.5 * (0.5 * (hi - lo) * x + 0.5 * (hi + lo)) ** 2)
          / math.sqrt(2.0 * math.pi)).ravel()
    return z, wt / wt.sum()


class LogisticProblem(_Base):
    r"""Bayesian logistic regression with an improper flat prior,
    ``V(theta) = sum_i softplus(-phi_i^T theta)``, ``phi_i = y_i x_i``, ``y_i = 2 Y_i - 1``.

    The weights ``0 < sigma(1 - sigma) <= 1/4`` of ``hess V`` (``sigma``: the sigmoid) give
    ``L = lambda_max(Phi^T Phi)/4`` and ``alpha = 0``.  Every
    expectation under ``N(b, Sigma)`` reduces to the one-dimensional marginals
    ``u_i = phi_i^T theta ~ N(phi_i^T b, phi_i^T Sigma phi_i)`` and is computed with a composite
    Gauss--Legendre rule.  ``mu*`` solves ``E grad V = 0``, ``E hess V = Sigma^{-1}`` and is
    certified by its residuals.
    """

    name = "logistic"
    #: float64 elements in one temporary of the quadrature loops (``2**24`` = 128 MiB): the rows
    #: per pass shrink, and the refined rule stops growing, so that no temporary exceeds it
    QUAD_BUDGET = 2 ** 24

    def __init__(self, d: int = 10, n: int = 20, data_seed: int = 0, screen: bool = True,
                 min_margin: float = 1e-3, max_screen: int = 200, init_scale: float = 1.0,
                 quad_panels: int = 64, quad_order: int = 16, quad_halfwidth: float = 13.0,
                 Phi: np.ndarray | None = None, feature_scale: float = 1.0,
                 scaled_feature: int = -1):
        r"""Screening (``screen=True``): starting at ``data_seed``, a seed is rejected if its data
        are linearly separable (no minimizer), if the Gordan margin of
        :func:`separability_certificate` is below ``min_margin`` (nearly separable: the optimum
        exists but is astronomically spread -- at ``s = 1``, seed 3 has margin ``7e-5`` and
        ``lambda_max(Sigma*) ~ 6e5``), or if the optimum cannot be certified; the next seed is
        tried.  Without screening any of these raises.

        ``feature_scale = s`` draws feature ``scaled_feature`` (default: the last) with
        standard deviation ``s`` instead of 1 (:func:`diao_logistic_data`): the features come
        from ``N(0, diag(1, .., s^2, .., 1))``, then the normalization ``lambda_max(X^T X) = 1``
        (so ``L = 1/4``), then the labels.  The local condition number at ``mu*``
        (:meth:`bw_hessian_spectrum`) grows like ``1/s^2`` for small ``s``: on the default data,
        ``s = 0.0908`` gives ``kappa_loc = 1e3`` and ``s = 0.0281`` gives ``1e4`` (the
        experiment); ``s = 1`` gives Diao et al.'s data (``kappa_loc = 99``), and one label of
        seed 0 differs from theirs below ``s = 0.0967``.  The labels, and with them
        separability and the screening, depend on ``s``.  The scaling acts on the data
        generation, so it cannot be combined with a given ``Phi``."""
        self.init_scale = float(init_scale)
        self.min_margin = float(min_margin)
        self.quad_order, self.quad_halfwidth = int(quad_order), float(quad_halfwidth)
        self.quad_panels0 = int(quad_panels)
        self.feature_scale = float(feature_scale)
        if not (np.isfinite(self.feature_scale) and self.feature_scale > 0):
            raise ValueError(f"feature_scale must be positive, got {feature_scale!r}")
        self.scaled_feature = int(scaled_feature)
        self.rejected: list[tuple[int, str]] = []
        if Phi is not None:
            if self.feature_scale != 1.0:
                raise ValueError("the feature scale acts on the data generation: it cannot be "
                                 "applied to a given Phi")
            self.data_seed_requested = self.data_seed = -1
            self.X = self.Y = None
            self._setup(np.asarray(Phi, dtype=float), strict=True)
            return
        if self.feature_scale != 1.0 and not -d <= self.scaled_feature < d:
            raise ValueError(f"scaled_feature {self.scaled_feature} out of range for d = {d}")
        seed = int(data_seed)
        for _ in range(max_screen):
            X, Y, _ = diao_logistic_data(seed, d, n, self.feature_scale, self.scaled_feature)
            try:
                self._setup((2.0 * Y - 1.0)[:, None] * X, strict=not screen)
            except (ValueError, ArithmeticError, FloatingPointError) as err:
                if not screen:
                    raise
                self.rejected.append((seed, str(err)))
                seed += 1
                continue
            self.data_seed_requested, self.data_seed = int(data_seed), seed
            self.X, self.Y = X, Y
            return
        raise RuntimeError(f"no admissible data set in seeds {data_seed}..{seed - 1}")

    @property
    def rejected_seeds(self) -> list[int]:
        return [s for s, _ in self.rejected]

    def _setup(self, Phi: np.ndarray, strict: bool):
        cert = separability_certificate(Phi)
        if cert.separable:
            raise ValueError("linearly separable data: the flat-prior problem has no minimizer")
        if cert.gordan_value < self.min_margin:
            raise ValueError(f"nearly separable data: Gordan margin {cert.gordan_value:.2e} "
                             f"< {self.min_margin:.0e}")
        self.cert = cert
        self.Phi = np.ascontiguousarray(Phi, dtype=float)
        self.n, self.d = self.Phi.shape
        self.L = 0.25 * float(np.linalg.eigvalsh(self.Phi.T @ self.Phi).max())
        self.alpha = 0.0
        self.quad_panels_max = max(self.quad_panels0,
                                   self.QUAD_BUDGET // (self.n * self.quad_order))
        self.reset_quadrature()
        self._solve_optimum()

    # -- quadrature -----------------------------------------------------------
    def _set_rule(self, panels: int):
        self.quad_panels = panels
        self.qz, self.qw = gauss_rule(panels, self.quad_order, self.quad_halfwidth)
        self.quad_sd_max = panels / 6.0

    def reset_quadrature(self):
        """Back to the initial rule, with fresh statistics.  ``protocol.run_task`` calls it, so
        a task's numbers do not depend on what the same process computed before."""
        self._set_rule(self.quad_panels0)
        self.n_refits = 0
        self.max_sd_seen = 0.0

    def _check_capacity(self, sd: np.ndarray):
        r"""Refine the rule when a marginal standard deviation exceeds its reach
        ``panels / 6``: to ``max(2 panels, 7.5 sd)`` panels, but at most ``quad_panels_max``
        (beyond it one row of the quadrature temporaries would exceed ``QUAD_BUDGET``; 52428
        panels, reach 8738, for ``n = 20``).  The rule is shared by all rows and kept for every
        later call, so one wide run makes the rest of the task pay for it.

        A rule used beyond its reach degrades gracefully: the integrand is linear in ``u``
        except for a kink of unit width, which the rule smears.  Measured on the gap: 64 panels
        (reach 10.7) give a row with sd 1.1e4 to 7e-8 relative, 1024 panels (reach 171) a row
        with sd 1.7e4 to 2e-9.  Without the cap, one BW-FISTA run (m = 1, K = 51680) that ended
        with sd 6.4e4 asked for 483217 panels, i.e. 295 GiB per temporary."""
        smax = float(np.max(sd)) if sd.size else 0.0
        self.max_sd_seen = max(self.max_sd_seen, smax)
        if smax > self.quad_sd_max and self.quad_panels < self.quad_panels_max:
            want = 7.5 * smax
            panels = (max(2 * self.quad_panels, int(math.ceil(want)))
                      if want < self.quad_panels_max else self.quad_panels_max)
            self._set_rule(min(panels, self.quad_panels_max))
            self.n_refits += 1

    def quad_stats(self) -> dict:
        """What the rule did since :meth:`reset_quadrature`; ``quad_capped`` means a marginal
        standard deviation exceeded the reach of the largest rule allowed."""
        return dict(quad_panels=int(self.quad_panels), quad_refits=int(self.n_refits),
                    quad_max_sd=float(self.max_sd_seen),
                    quad_capped=bool(self.max_sd_seen > self.quad_sd_max))

    def _rows_per_pass(self, chunk: int) -> int:
        """``chunk``, or fewer rows if one ``[rows, n, nodes]`` temporary would exceed
        ``QUAD_BUDGET``.  The results do not depend on it, bit for bit."""
        return max(1, min(int(chunk), self.QUAD_BUDGET // (self.n * self.qz.size)))

    def marginals(self, b, A):
        """Means and standard deviations ``[R, n]`` of ``u_i = phi_i^T theta``,
        ``theta ~ N(b, A A^T)``."""
        mu = b @ self.Phi.T                                        # [R, n]
        PA = np.einsum("nd,rde->rne", self.Phi, A)                 # rows phi_i^T A
        var = (PA * PA).sum(-1)                                    # phi^T A A^T phi
        return mu, np.sqrt(var)

    # -- pointwise ----------------------------------------------------------
    def value(self, Y):
        return softplus(-(Y @ self.Phi.T)).sum(-1)

    def grad(self, Y):
        return -expit(-(Y @ self.Phi.T)) @ self.Phi

    def hess(self, Y):
        s = expit(Y @ self.Phi.T)
        return np.einsum("...n,nd,ne->...de", s * (1.0 - s), self.Phi, self.Phi)

    # -- oracles ------------------------------------------------------------
    def _expect(self, b, A, chunk: int = 256):
        """``(E sigmoid(-u_i), E s(1-s)(u_i), E softplus(-u_i))``, each ``[R, n]``."""
        mu, sd = self.marginals(b, A)
        self._check_capacity(sd)
        chunk = self._rows_per_pass(chunk)
        out1 = np.empty_like(mu)
        out2 = np.empty_like(mu)
        out3 = np.empty_like(mu)
        for lo in range(0, mu.shape[0], chunk):
            u = mu[lo:lo + chunk, :, None] + sd[lo:lo + chunk, :, None] * self.qz
            sneg = expit(-u)
            out1[lo:lo + chunk] = sneg @ self.qw
            out2[lo:lo + chunk] = (sneg * (1.0 - sneg)) @ self.qw
            out3[lo:lo + chunk] = softplus(-u) @ self.qw
        return out1, out2, out3

    def oracle_exact(self, b, A):
        Es, Ew, _ = self._expect(b, A)
        p = -Es @ self.Phi
        M = np.einsum("rn,nd,ne->rde", Ew, self.Phi, self.Phi)
        return p, M

    def draw(self, gen: np.random.Generator, m: int):
        return gen.standard_normal((m, self.d))

    def oracle_mc(self, b, A, X):
        r"""Hessian Monte Carlo oracle: ``Y_r = b + A X_r``; returns
        ``(mean_r grad V(Y_r), mean_r hess V(Y_r))`` without forming per-sample Hessians
        (``hess V`` is linear in the weights ``s(1-s)``)."""
        mu = b @ self.Phi.T                                         # [R, n]
        PA = np.einsum("nd,rde->rne", self.Phi, A)                  # [R, n, d]
        u = mu[:, None, :] + X @ np.swapaxes(PA, 1, 2)              # [R, m, n]
        sneg = expit(-u)
        p = -sneg.mean(1) @ self.Phi
        w = (sneg * (1.0 - sneg)).mean(1)
        M = np.einsum("rn,nd,ne->rde", w, self.Phi, self.Phi)
        return p, M

    def oracle_from_samples(self, b, A, X):
        Y = b[:, None, :] + X @ np.swapaxes(A, 1, 2)
        return self.grad(Y).mean(1), self.hess(Y).mean(1)

    # -- objective --------------------------------------------------------
    def free_energy(self, b, A):
        _, _, Esp = self._expect(b, A)
        S = A @ np.swapaxes(A, -1, -2)
        ld = np.linalg.slogdet(S)[1]
        return Esp.sum(-1) - 0.5 * ld - 0.5 * self.d * (1.0 + LOG2PI)

    def gap(self, b, A, chunk: int = 256):
        r"""``F(mu) - F(mu*)`` by paired differences at the optimum.

        Potential part: ``sum_i E[softplus(-u_i) - softplus(-u*_i)]`` with the same nodes,
        where ``u - u* = dmu + ds z`` is formed from ``b - b*`` and ``Sigma - Sigma* =
        D A + A* D`` (``D = A - A*``) and ``softplus(a) - softplus(a') =
        log1p(sigmoid(a') expm1(a - a'))``; entropy part ``-1/2 sum log1p(nu)`` with ``nu`` the
        eigenvalues of ``A*^{-1} (Sigma - Sigma*) A*^{-1}``.  Both parts are first order in the
        deviation and accurate to ~1e-16 of it, so the second-order gap keeps its digits far
        below ``1e-16 |F*|``.  ``A`` must be symmetric.
        """
        R = b.shape[0]
        db = b - self.b_star
        D = A - self.A_star
        dS = LA.sym(D @ A + self.A_star @ D)
        dmu = db @ self.Phi.T                                       # [R, n]
        dvar = np.einsum("nd,rde,ne->rn", self.Phi, dS, self.Phi)
        var = self.var_star + dvar
        sd = np.sqrt(np.clip(var, 0.0, None))
        self._check_capacity(sd)
        chunk = self._rows_per_pass(chunk)
        ds = dvar / (sd + self.sd_star)
        ustar = self.mu_star[None, :, None] + self.sd_star[None, :, None] * self.qz
        sig_star = expit(-ustar)
        sp_star = None
        pot = np.empty(R)
        for lo in range(0, R, chunk):
            sl = slice(lo, lo + chunk)
            delta = dmu[sl, :, None] + ds[sl, :, None] * self.qz      # u - u*
            a_minus = -delta                                          # (-u) - (-u*)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                acc = np.log1p(sig_star * np.expm1(a_minus))
            big = np.abs(delta) > 30.0
            if np.any(big):
                if sp_star is None:
                    sp_star = softplus(-ustar)
                u = ustar + delta
                acc = np.where(big, softplus(-u) - sp_star, acc)
            pot[sl] = (acc @ self.qw).sum(-1)
        nu = np.linalg.eigvalsh(LA.sym(self.A_star_inv @ dS @ self.A_star_inv))
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -0.5 * np.log1p(nu).sum(-1)
        out = pot + ent
        return np.where(np.isfinite(out), out, np.inf)

    # -- the variational optimum -------------------------------------------
    def _residuals(self, b, A):
        p, M = self.oracle_exact(b, A)
        Sinv = np.linalg.inv(A[0] @ A[0])
        return (float(np.linalg.norm(p[0])),
                float(np.linalg.norm(M[0] - Sinv) / np.linalg.norm(Sinv)))

    def _solve_optimum(self, max_iter: int = 200_000, certify: float = 1e-10):
        r"""``mu*`` from the first-order conditions ``E grad V = 0``, ``E hess V = Sigma^{-1}``.

        1. Exact-oracle FISTA (``q = 0``, ``h = 1/L``) from ``mu_0`` with the gradient restart
           of O'Donoghue & Candes (2015) -- globally convergent (``F`` is convex) and linear
           near the optimum (``hess V`` is positive definite there); run until the residuals
           stop improving.
        2. Polish with the natural fixed point ``Sigma <- M^{-1}``, ``b <- b - M^{-1} p``
           (Opper & Archambeau 2009), each step accepted only if it lowers the residuals.
        3. Certify: both residuals below ``certify``, else ``ArithmeticError``.
        """
        h = 1.0 / self.L
        b, A = self.init_state(1)
        bp, Ap = b.copy(), A.copy()
        t = 0.0
        self.n_restarts = 0
        best = (np.inf, None)
        stall = 0
        for it in range(max_iter):
            beta, t = cp_step(t, 0.0)
            bY, AY = b + beta * (b - bp), A + beta * (A - Ap)
            p, M = self.oracle_exact(bY, AY)
            bn = bY - h * p
            An, _ = LA.entropy_prox(AY - h * (M @ AY), h)
            if not (np.all(np.isfinite(bn)) and np.all(np.isfinite(An))):
                raise FloatingPointError("FISTA for the optimum diverged")
            #  gradient restart (t = 1 makes the next beta zero; t = 0 would give beta = -1,
            #  harmless only at k = 0 where T_0 = T_{-1})
            if (np.sum((bY - bn) * (bn - b)) + np.sum((AY - An) * (An - A))) > 0.0:
                t = 1.0
                self.n_restarts += 1
            bp, Ap, b, A = b, A, bn, An
            if it % 50 == 49:
                r = sum(self._residuals(b, A))
                if r < best[0] * 0.999:
                    best, stall = (r, (b.copy(), A.copy())), 0
                else:
                    stall += 1
                if r < 1e-14 or stall >= 20:
                    break
        self.warm_iters = it + 1
        b, A = best[1] if best[1] is not None else (b, A)
        r0 = sum(self._residuals(b, A))
        self.fixed_point_iters = 0
        for _ in range(200):
            p, M = self.oracle_exact(b, A)
            Minv = np.linalg.inv(M)
            bn = b - np.einsum("rij,rj->ri", Minv, p)
            An = LA.sqrtm_psd(LA.sym(Minv))
            r1 = sum(self._residuals(bn, An))
            if not r1 < r0:
                break
            b, A, r0 = bn, An, r1
            self.fixed_point_iters += 1
        self.b_star, self.A_star = b[0].copy(), LA.sym(A[0])
        self.Sigma_star = self.A_star @ self.A_star
        self.A_star_inv = np.linalg.inv(self.A_star)
        self.res_mean, self.res_cov = self._residuals(b, A)
        if not (self.res_mean < certify and self.res_cov < certify):
            raise ArithmeticError(f"optimum not certified: residuals {self.res_mean:.2e}, "
                                  f"{self.res_cov:.2e}")
        self.F_star = float(self.free_energy(b, A)[0])
        mu, sd = self.marginals(b, A)
        self.mu_star, self.sd_star, self.var_star = mu[0], sd[0], sd[0] ** 2

    def quadrature_audit(self, b, A, refine: int = 3) -> dict:
        """Change of ``(F, p, M)`` when the rule is refined ``refine``-fold."""
        keep = self.quad_panels
        p1, M1 = self.oracle_exact(b, A)
        F1 = self.free_energy(b, A)
        self._set_rule(keep * refine)
        p2, M2 = self.oracle_exact(b, A)
        F2 = self.free_energy(b, A)
        self._set_rule(keep)
        return dict(dF=float(np.abs(F1 - F2).max()), dp=float(np.abs(p1 - p2).max()),
                    dM=float(np.abs(M1 - M2).max() / np.abs(M1).max()))

    def facts(self) -> dict:
        f = self._common_facts()
        f.update(n=self.n, data_seed=self.data_seed, data_seed_requested=self.data_seed_requested,
                 rejected=[dict(seed=a, reason=r) for a, r in self.rejected],
                 min_margin=self.min_margin, separability=self.cert.as_dict(),
                 F_star=self.F_star, res_mean=self.res_mean, res_cov=self.res_cov,
                 fixed_point_iters=self.fixed_point_iters, quad_panels=self.quad_panels,
                 quad_order=self.quad_order, quad_halfwidth=self.quad_halfwidth,
                 sd_star_max=float(self.sd_star.max()),
                 #  no sharper constant than the paper's 2 L^2 for this potential
                 sigma_b2_sharp_unit=2.0 * self.L ** 2)
        #  alpha = 0 makes the global kappa infinite; what the iterations see near mu* is the
        #  BW Hessian there (the quadratic's equals [alpha, 2L], so kappa_loc = kappa)
        w = self.bw_hessian_spectrum()
        f.update(feature_scale=self.feature_scale, scaled_feature=self.scaled_feature % self.d,
                 bw_hess_min=float(w[0]), bw_hess_max=float(w[-1]),
                 kappa_loc=float(self.L / w[0]))
        return f


def make_problem(name: str, **kw):
    if name == "quadratic":
        keys = ("d", "kappa", "center", "basis_seed", "init_scale", "normalization")
        return QuadraticProblem(**{k: kw[k] for k in keys if k in kw and kw[k] is not None})
    if name == "logistic":
        keys = ("d", "n", "data_seed", "screen", "min_margin", "init_scale", "feature_scale",
                "scaled_feature")
        return LogisticProblem(**{k: kw[k] for k in keys if k in kw and kw[k] is not None})
    raise ValueError(f"unknown problem {name!r}")
