r"""``report.md`` of a finished run.

Sections: the setting and its constants, the methods (with the momentum weights actually run),
the protocol, results under the tuned and the theory steps, the equal-budget comparison, rate
fits, step-selection diagnostics, every theory check, a simulation sanity check (quadratic: Monte
Carlo means against closed-form expectations), automatically extracted findings, and figures.
Only ``config.json``, ``problem.json`` and ``results.json`` are read, so ``python -m vi_bench
report OUT`` rebuilds everything without rerunning.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .protocol import RESOLUTION

LABEL = {"bw-fista": "BW-FISTA", "fb-gvi": "FB-GVI", "bw-fista-q0": "BW-FISTA (q=0)"}
METRIC = {"gap": "F(μ_K) − F*", "w2sq": "W₂²(μ_K, μ*)", "lift_dist2": "‖T_K − T*‖²",
          "min_gap": "min_k F(μ_k) − F* (best iterate)"}
FLOOR = RESOLUTION  # simulated values below this are float64 rounding noise (protocol.py)
Z_WARN = 4.0       # |z| of a Monte Carlo mean against its exact expectation worth listing
#  float64 resolution of that comparison, relative to the gap: the runs' own evaluation of the gap
#  (accurate near mu*, ~1e-10 relative near mu_0 at kappa = 1e4) and the recursion's rounding,
#  which grows like K eps, and like K^2 eps under momentum (exact_quadratic.py; measured <= 6 K eps
#  for FB-GVI and <= 0.3 K^2 eps for BW-FISTA).  It only matters at steps too small to move the
#  iterate, where the standard error falls below it.
SIM_REL = 1e-9
EPS = 2.0 ** -52


def float_resolution(K: int) -> float:
    """Relative float64 resolution of 'Monte Carlo mean vs exact expectation' at horizon ``K``."""
    return SIM_REL + K * K * EPS


# ===========================================================================
#  formatting
# ===========================================================================
def _f(x, p: int = 3) -> str:
    if x is None:
        return "–"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "∞" if x > 0 else "−∞"
    if x == 0:
        return "0"
    if 1e-2 <= abs(x) < 1e4:
        return f"{x:.{p}g}"
    return f"{x:.{p - 1}e}"


def _tab(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(_f(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def _pm(mean, se) -> str:
    if se is None or not np.isfinite(se) or se == 0:
        return _f(mean)
    return f"{_f(mean)} ± {_f(se, 2)}"


# ===========================================================================
#  data helpers
# ===========================================================================
def _index(rows, *keys):
    out = {}
    for r in rows:
        out[tuple(r.get(k) for k in keys)] = r
    return out


def _slope(x, y, floor=FLOOR):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > max(floor, 0.0))
    if ok.sum() < 2:
        return float("nan"), int(ok.sum())
    A = np.vstack([np.log(x[ok]), np.ones(ok.sum())]).T
    return float(np.linalg.lstsq(A, np.log(y[ok]), rcond=None)[0][0]), int(ok.sum())


def _linrate(K, y, floor=FLOOR):
    r"""Per-iteration factor ``rho`` of a fit ``y ~ C rho^K`` (points above ``floor``)."""
    K, y = np.asarray(K, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(y) & (y > max(floor, 0.0))
    if ok.sum() < 2:
        return float("nan"), int(ok.sum())
    A = np.vstack([K[ok], np.ones(ok.sum())]).T
    return float(np.exp(np.linalg.lstsq(A, np.log(y[ok]), rcond=None)[0][0])), int(ok.sum())


def _paired(eval_rows, regime, m, K, a, b):
    r"""Mean and standard error over the shared held-out seeds of ``log10(gap_a / gap_b)``."""
    ga = {r["seed"]: r["gap"] for r in eval_rows
          if (r["regime"], r["m"], r["K"], r["method"]) == (regime, m, K, a)}
    gb = {r["seed"]: r["gap"] for r in eval_rows
          if (r["regime"], r["m"], r["K"], r["method"]) == (regime, m, K, b)}
    d = []
    for s in sorted(set(ga) & set(gb)):
        x, y = ga[s], gb[s]
        if not (np.isfinite(x) and np.isfinite(y)) or (x < FLOOR and y < FLOOR):
            continue                                   # rounding noise on both sides: a tie
        d.append(math.log10(max(x, FLOOR)) - math.log10(max(y, FLOOR)))
    if not d:
        return None
    d = np.asarray(d)
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
    return float(d.mean()), se, len(d)


def _val(r):
    r"""The number compared across methods: the exact expectation where it exists (quadratic:
    noise-free and floor-free), otherwise the held-out mean."""
    v = r.get("exact_gap")
    return float(v) if v is not None else float(r["gap_mean"])


def _floor_of(r):
    return 0.0 if r.get("exact_gap") is not None else FLOOR


def _cmp(a, b):
    r"""``(ratio, tie)`` of two summary rows."""
    if a is None or b is None:
        return float("nan"), False
    va, vb = _val(a), _val(b)
    fl = max(_floor_of(a), _floor_of(b))
    if va < fl and vb < fl and fl > 0:
        return float("nan"), True
    if not (np.isfinite(va) and np.isfinite(vb)) or vb <= 0:
        return float("nan"), False
    return va / vb, False


def _gtxt(r, stoch):
    mark = "†" if np.isfinite(r["gap_mean"]) and r["gap_mean"] < FLOOR else ""
    val = (_pm(r["gap_mean"], r["gap_se"]) if stoch else _f(r["gap_mean"])) + mark
    if stoch:
        val += f" [{_f(r['gap_median'])}]"
    if r.get("gap_n_div"):
        val += f" ({r['gap_n_div']} diverged)"
    return val


# ===========================================================================
#  sections
# ===========================================================================
def _feature_scale_txt(facts) -> str:
    """The logistic feature scaling: one feature drawn with standard deviation ``s``."""
    if facts.get("feature_scale", 1.0) == 1.0:
        return ""
    j, s = facts["scaled_feature"] + 1, _f(facts["feature_scale"])
    return (f" Feature {j} is drawn with standard deviation {s} instead of 1, before that "
            "scaling and before the labels.")


def _setting(cfg, facts) -> str:
    out = ["## 1. Setting", ""]
    s = facts.get("init_scale", 1.0)
    if facts["name"] == "quadratic":
        norm = facts.get("normalization", "unit_alpha")
        norm_txt = ("normalization `fixed_L` (the paper's): $L = 1$, so a large "
                    "$\\kappa$ shows up as a wide target, $\\mathrm{spec}(\\Sigma^\\star) = "
                    "[1, \\kappa]$" if norm == "fixed_L" else
                    "normalization `unit_alpha`: $\\alpha = 1$, $\\mathrm{spec}(\\Sigma^\\star) = "
                    "[1/\\kappa, 1]$")
        out.append(
            f"**(a) Strongly convex case: quadratic potential.** $V(x)=\\tfrac12(x-c)^\\top "
            f"Q(x-c)$ on $\\mathbb R^{{{facts['d']}}}$. The eigenvalues of $Q$ are geometrically "
            f"spaced in $[\\alpha, L] = [{_f(facts['alpha'])}, {_f(facts['L'])}]$ "
            f"($\\kappa = {_f(facts['kappa'])}$; {norm_txt}) in a random orthonormal basis (seed "
            f"{facts.get('basis_seed', 0)}), and $c = {facts.get('center', 0.5)}\\cdot\\mathbf 1$. "
            "The target $\\pi \\propto e^{-V}$ is Gaussian, so $\\mu^\\star = \\pi = N(c, Q^{-1})$."
            " Every expectation is in closed form: the theory checks compare each guarantee with"
            " the **exact** expectation of the measured quantity (per-eigendirection recursions"
            " of the first two moments), not with a Monte Carlo estimate.")
    else:
        rej = facts.get("rejected") or []
        rejs = (f"; seed {facts['data_seed_requested']} was requested, rejected: "
                + ", ".join(f"{r['seed']} ({r['reason']})" for r in rej)) if rej else ""
        out.append(
            "**(b) Convex-only case: Bayesian logistic regression with a flat (Lebesgue) "
            "prior.** $V(x) = -\\sum_{i=1}^n \\log p(y_i\\mid\\phi_i, x)$, "
            "$p(1\\mid\\phi,x)=\\sigma(\\langle\\phi,x\\rangle)$, on "
            f"$\\mathbb R^{{{facts['d']}}}$ with $n = {facts['n']}$ points generated as in Diao "
            f"et al. (data seed {facts['data_seed']}{rejs}); the features are scaled so that "
            f"$\\nabla^2 V \\preceq {_f(facts['L'])}\\,I$, and $\\alpha = 0$."
            + _feature_scale_txt(facts)
            + (f" Locally the problem is strongly convex: the Bures–Wasserstein Hessian of "
               f"$\\mathcal F$ at $\\mu^\\star$ has spectrum $[{_f(facts['bw_hess_min'])}, "
               f"{_f(facts['bw_hess_max'])}]$, so $\\kappa_{{\\mathrm{{loc}}}} = "
               f"L/\\lambda_{{\\min}} = "
               f"{_f(facts['kappa_loc'])}$." if "kappa_loc" in facts else "")
            + " Non-separability is "
            "certified by two linear programs (Gordan margin "
            f"{_f(facts['separability']['gordan_value'])} ≥ {_f(facts['min_margin'])}), so "
            "$\\pi$ is a probability measure and the Gaussian VI optimum $\\mu^\\star$ exists; it "
            f"is computed to fixed-point residuals {_f(facts['res_mean'])} (mean) and "
            f"{_f(facts['res_cov'])} (covariance). Expectations along the runs use "
            f"{facts['quad_panels']}-panel Gauss–Legendre rules of order {facts['quad_order']} "
            "on the one-dimensional marginals $\\langle\\phi_i, X\\rangle$; the gap is evaluated "
            "by paired differences against $\\mu^\\star$ (accurate far below $10^{-14}$). The "
            "theory checks use Monte Carlo means over the held-out seeds (3-standard-error rule).")
    out += ["", "$\\mathcal F(\\mu) = \\mathbb E_\\mu[V] - \\mathrm{Ent}(\\mu)$ over Gaussians "
            "$\\mu = N(b, AA^\\top)$, $\\mu_0 = N(0, " + _f(s) + "^2 I)$.", ""]
    rows = [("dimension $d$", facts["d"]), ("smoothness $L$", facts["L"]),
            ("strong convexity $\\alpha$", facts["alpha"]),
            ("$\\kappa = L/\\alpha$", facts["kappa"]),
            ("$R^2 = \\|T_0 - T^\\star\\|^2 = W_2^2(\\mu_0,\\mu^\\star)$", facts["R2"]),
            ("$\\mathrm{tr}\\,\\Sigma^\\star$", facts["tr_Sigma_star"]),
            ("$\\lambda_{\\max}(\\Sigma^\\star)$, $\\lambda_{\\min}(\\Sigma^\\star)$",
             f"{_f(facts['lmax_Sigma_star'])}, {_f(facts['lmin_Sigma_star'])}"),
            ("$\\zeta(T_0) = \\|A_0\\|_F$", facts["zeta_id"]),
            ("$\\mathcal F(\\mu_0) - \\mathcal F^\\star$", facts["gap0"])]
    if "kappa_loc" in facts:
        rows.insert(4, ("$\\kappa_{\\mathrm{loc}} = L/\\lambda_{\\min}$ "
                        "(BW Hessian at $\\mu^\\star$)", facts["kappa_loc"]))
    out.append(_tab(["quantity", "value"], rows))
    return "\n".join(out)


def _oracle(cfg, prob) -> str:
    out = ["", "**Oracle.** "]
    if cfg["oracle"] == "det":
        out[-1] += ("Exact: $\\mathbb E_{\\mu}[\\nabla V]$ and $\\mathbb E_\\mu[\\nabla^2 V]$ "
                    "at the current (extrapolated) point.")
        return "\n".join(out)
    out[-1] += ("Hessian Monte Carlo with batch $m$: $\\hat p = \\frac1m\\sum_j \\nabla V(X_j)$, "
                "$\\hat M = \\frac1m\\sum_j\\nabla^2 V(X_j)$, $X_j = b + A\\xi_j$, "
                "$\\xi_j\\sim N(0,I)$ "
                "i.i.d.; both methods receive the same oracle at the point where they query it, "
                "and the same draws $\\xi$ (common random numbers). ")
    unit = "2L^2/m" if cfg["constants"] == "manuscript" else "c/m$ with the problem's own $c"
    consts = prob["constants"]
    if all("sigma2" in c for c in consts.values()):
        out[-1] += ("Constants of the stochastic oracle, variance $\\le \\sigma^2\\zeta(T)^2$ "
                    f"({cfg['constants']} constants: $\\sigma^2 = {unit}$, "
                    "$\\zeta(T) = \\|A\\|_F$):")
        rows = [(k, c["sigma2"], c["sigmabar2"]) for k, c in consts.items()]
        out += ["", _tab(["m", "σ²", "σ̄² = 2σ²[(ζ(T₀) + R)² + R²]"], rows)]
    else:                                    # a run made with the statements before 2026-11-29
        out[-1] += (f"Constants of the oracle assumption ({cfg['constants']} constants: "
                    f"$\\sigma_b^2 = {unit}$, $\\sigma_a = 0$, $\\zeta(T) = \\|A\\|_F$):")
        rows = [(k, c["sigma_b2"], c["sigma0_2"], c["sigma1_2"], c["sigmabar2"])
                for k, c in consts.items()]
        out += ["", _tab(["m", "σ_b²", "σ₀²", "σ₁²", "σ̄² = σ₀² + σ₁² R²"], rows)]
    return "\n".join(out)


def _methods(cfg, facts) -> str:
    am = cfg.get("alpha_mom")
    a = facts["alpha"] if am is None else am
    out = ["", "## 2. Methods", ""]
    if "bw-fista" in cfg["methods"]:
        txt = ("* **BW-FISTA** (W-FISTA on the Bures–Wasserstein lift): forward step on the "
               "potential energy at the extrapolated point, backward (proximal) step on the "
               "negative entropy, extrapolation with the Chambolle–Pock weights that cover the "
               "convex and the strongly convex case at once: $q = \\alpha h$ with $\\alpha = "
               + _f(a) + ("$ (the problem's modulus" if am is None
                          else "$ (override via `--alpha-mom`")
               + "), $t_0 = 0$, $t_{k+1} = \\tfrac12\\big(1 - q t_k^2 + "
               "\\sqrt{(1 - q t_k^2)^2 + 4t_k^2}\\big)$, "
               "$\\beta_k = \\frac{t_k - 1}{t_{k+1}}"
               "\\cdot\\frac{1 - q t_{k+1}}{1 - q}$. For $q = 0$ these are Beck–Teboulle's weights.")
        if am is None and a == 0:
            txt += " Here $\\alpha = 0$, so the convex weights are used."
        elif am is not None and am > facts["alpha"] * (1 + 1e-12):
            txt += (f" **The override exceeds the problem's modulus $\\alpha = "
                    f"{_f(facts['alpha'])}$: no theorem covers these runs (a heuristic), so "
                    "BW-FISTA is not checked against any guarantee.**")
        elif am is not None:
            txt += (f" The override is at most the problem's $\\alpha = {_f(facts['alpha'])}$, "
                    "so the theorems with $\\alpha = $ the override cover these runs and are "
                    "the ones checked.")
        out.append(txt)
    if "fb-gvi" in cfg["methods"]:
        out.append("* **FB-GVI** (Diao, Balasubramanian, Chewi & Salim, ICML 2023): the same "
                   "forward step at the current iterate followed by the JKO step of the entropy,"
                   " no momentum.")
    if "bw-fista-q0" in cfg["methods"]:
        out.append("* **BW-FISTA (q=0)**: ablation, Beck–Teboulle weights regardless of "
                   "$\\alpha$.")
    return "\n".join(out)


def _protocol(cfg) -> str:
    g = np.asarray(cfg["gammas"], dtype=float)
    stoch = cfg["oracle"] == "stoch"
    out = ["", "## 3. Protocol (fresh runs, last iterate)", "",
           f"* Horizons $K \\in \\{{{', '.join(str(k) for k in cfg['horizons'])}\\}}$"
           + (f", batch sizes $m \\in \\{{{', '.join(str(b) for b in cfg['batches'])}\\}}$"
              if stoch else "") + ". **Every reported number comes from a fresh run of exactly "
           "$K$ iterations started at $\\mu_0$**; no horizon reuses the prefix of a longer run, "
           "and only the last iterate $\\mu_K$ is reported (the guarantees are last-iterate "
           "guarantees; the one exception, Diao et al.'s best-iterate Thm 5.7, is labelled).",
           f"* **Tuned step.** Grid $hL \\in [{_f(g.min())}, {_f(g.max())}]$, {len(g)} log-spaced "
           "values. " + (f"Each value is run on {cfg['n_tune']} tuning seeds" if stoch else
                         "Each value is run once") + f"; the step with the smallest "
           f"**{cfg['tune_stat']}** last-iterate gap is selected (a diverged run counts as "
           "$+\\infty$).",
           "* **Theory step.** BW-FISTA: Thm A ($h = 1/L$) with the exact oracle, otherwise the "
           "minimiser of Thm B's bound at horizon $K$ over its "
           "admissible steps. FB-GVI: $\\eta = 1/L$ with the exact oracle (Diao Thm 5.2/5.4), "
           "otherwise the minimiser of Diao Thm 5.7 (convex; best iterate) or 5.8 (strongly "
           "convex) in the form their proofs establish, with the batch-$m$ variance (our "
           "extension).",
           ("* **Held-out evaluation.** Both steps are rerun on " + str(cfg["n_eval"])
            + " fresh seeds whose noise streams are disjoint from tuning (and shared by both "
              "methods and regimes); reported are means, medians and interquartile ranges over "
              "these seeds." if stoch else
            "* **Evaluation.** With the exact oracle the runs are deterministic: the tuned "
            "and theory steps are rerun once."),
           "* **Theory checks.** Every guarantee whose step conditions hold at the evaluated "
           "$(K, h)$ is compared with the measured quantity: exact expectations on the quadratic,"
           " deterministic values with the exact oracle, otherwise the Monte Carlo mean "
           "(`pass` if mean ≤ bound, `inconclusive` if only mean − 3 se ≤ bound, `VIOLATION` "
           "otherwise). Diao et al.'s best-iterate bound is compared with the minimum over "
           f"{cfg.get('n_track', 40)} log-spaced iterations, which is at least the minimum over "
           "all iterations, so a pass is conclusive."]
    return "\n".join(out)


def _results_tables(cfg, res) -> tuple[str, dict]:
    summ = res["summary"]
    idx = _index(summ, "regime", "method", "m", "K")
    sel = _index(res["selection"], "method", "m", "K")
    methods = list(cfg["methods"])
    stoch = cfg["oracle"] == "stoch"
    exact = any("exact_gap" in r for r in summ)
    batches = [int(b) for b in cfg["batches"]] if stoch else [0]
    facts_out = dict(cells=[], theory_cells=[])
    out = ["", "## 4. Results", ""]
    txt = []
    if stoch:
        txt.append("Simulated gaps are means ± one standard error over the held-out seeds "
                   "(median in brackets).")
    else:
        txt.append("Simulated gaps are the values of the float64 runs.")
    txt.append(f"`†` marks a value below {_f(FLOOR)}, i.e. float64 rounding noise (long runs "
               "plateau at 1e-29..1e-25).")
    if exact:
        txt.append("`E gap` is the exact expectation from the closed-form recursion (no "
                   "Monte Carlo error and no float floor), and `BW/FB` is its ratio (< 1: "
                   "BW-FISTA better).")
    else:
        txt.append("`BW/FB` is the ratio of the simulated means (< 1: BW-FISTA better; `tie†`"
                   " when both are below the resolution).")
    if stoch:
        txt.append("`paired` is the geometric-mean ratio over the shared held-out seeds, "
                   "$10^{\\bar d}$ with $d = \\log_{10}(\\text{gap}_{BW}/\\text{gap}_{FB})$ (seeds "
                   "where both are below the resolution are ties and dropped), and `*` marks "
                   "$|\\bar d| > 2\\,\\mathrm{se}$.")
    out.append(" ".join(txt))
    for regime in cfg["regimes"]:
        out += ["", f"### 4.{1 if regime == 'tuned' else 2} {regime.capitalize()} step", ""]
        header = ["m", "K"] if stoch else ["K"]
        for meth in methods:
            header += [f"{LABEL[meth]} $hL$", f"{LABEL[meth]} gap"]
            if exact:
                header += [f"{LABEL[meth]} E gap"]
        both = "bw-fista" in methods and "fb-gvi" in methods
        if both:
            header += ["BW/FB"] + (["paired"] if stoch else [])
        if regime == "theory":
            header += ["notes"]
        rows = []
        for m in batches:
            for K in cfg["horizons"]:
                row = [m, K] if stoch else [K]
                notes = []
                for meth in methods:
                    r = idx.get((regime, meth, m, K))
                    if r is None:
                        row += ["–", "–"] + (["–"] if exact else [])
                        continue
                    gtxt = f"{r['gamma']:.3g}"
                    if regime == "tuned":
                        s_ = sel.get((meth, m, K))
                        if s_ and s_["at_lower_edge"]:
                            gtxt += " (grid min)"
                        elif s_ and s_["at_upper_edge"]:
                            gtxt += " (grid max)"
                        if s_ and s_.get("at_floor"):
                            gtxt += " †"
                    elif r.get("theory_note"):
                        notes.append(f"{LABEL[meth]}: {r['theory_note']}")
                    row += [gtxt, _gtxt(r, stoch)] + ([_f(r.get("exact_gap"))] if exact else [])
                if both:
                    a, b = idx.get((regime, "bw-fista", m, K)), idx.get((regime, "fb-gvi", m, K))
                    ratio, tie = _cmp(a, b)
                    row.append("tie†" if tie else _f(ratio, 4))
                    cell = dict(m=m, K=K, ratio=ratio, tie=tie)
                    if stoch:
                        p = _paired(res["eval"], regime, m, K, "bw-fista", "fb-gvi")
                        if p:
                            sig = abs(p[0]) > 2 * p[1]
                            row.append(f"{_f(10 ** p[0], 4)}{'*' if sig else ''}")
                            cell.update(paired=10 ** p[0], sig=sig)
                        else:
                            row.append("tie†")
                    facts_out["cells" if regime == "tuned" else "theory_cells"].append(cell)
                if regime == "theory":
                    row.append("; ".join(notes) if notes else "")
                rows.append(row)
        out.append(_tab(header, rows))
    return "\n".join(out), facts_out


def _noise_free(cfg, res) -> tuple[str, list]:
    r"""Quadratic only: the best *expected* last-iterate gap over the step grid, per method --
    the comparison with the tuning noise removed."""
    sel = _index(res["selection"], "method", "m", "K")
    if not any("exact_best" in s_ for s_ in res["selection"]):
        return "", []
    stoch = cfg["oracle"] == "stoch"
    batches = [int(b) for b in cfg["batches"]] if stoch else [0]
    methods = list(cfg["methods"])
    rows, cells = [], []
    for m in batches:
        for K in cfg["horizons"]:
            row = [m, K] if stoch else [K]
            for meth in methods:
                s_ = sel.get((meth, m, K))
                if not s_ or "exact_best" not in s_:
                    row += ["–", "–", "–"]
                    continue
                row += [f"{s_['gamma_exact']:.3g}", _f(s_["exact_best"]),
                        _f(s_["exact_at_selected"] / s_["exact_best"], 3)
                        if s_["exact_best"] > 0 else "–"]
            a, b = sel.get(("bw-fista", m, K)), sel.get(("fb-gvi", m, K))
            if a and b and "exact_best" in a and "exact_best" in b and b["exact_best"] > 0:
                ratio = a["exact_best"] / b["exact_best"]
                row.append(_f(ratio, 4))
                cells.append(dict(m=m, K=K, ratio=ratio))
            elif "bw-fista" in methods and "fb-gvi" in methods:
                row.append("–")
            rows.append(row)
    header = ["m", "K"] if stoch else ["K"]
    for meth in methods:
        header += [f"{LABEL[meth]} best $hL$", f"{LABEL[meth]} best E gap",
                   f"{LABEL[meth]} tuned / best"]
    if "bw-fista" in methods and "fb-gvi" in methods:
        header.append("BW/FB (best)")
    out = ["", "### 4.1b Noise-free tuning (quadratic)", "",
           "The smallest **expected** last-iterate gap over the same step grid (exact recursion)"
           " and the step that attains it: the comparison of the methods with the tuning noise "
           "removed. `tuned / best` is the expected gap at the step selected on the tuning "
           "seeds divided by this optimum (1 = the seeds found the best grid step).", "",
           _tab(header, rows)]
    return "\n".join(out), cells


def _budget(cfg, res) -> tuple[str, list]:
    if cfg["oracle"] != "stoch" or "tuned" not in cfg["regimes"]:
        return "", []
    summ = [r for r in res["summary"] if r["regime"] == "tuned"]
    by = defaultdict(list)
    for r in summ:
        by[r["oracle_calls"]].append(r)
    rows, found = [], []
    methods = list(cfg["methods"])
    for B in sorted(by):
        ms = {r["m"] for r in by[B]}
        if len(ms) < 2:
            continue
        row = [B]
        best = {}
        for meth in methods:
            rs = [r for r in by[B] if r["method"] == meth and np.isfinite(_val(r))]
            if not rs:
                row += ["–"]
                continue
            r = min(rs, key=_val)
            best[meth] = r
            row += [f"{_f(_val(r))} (m={r['m']}, K={r['K']})"]
        if "bw-fista" in best and "fb-gvi" in best:
            ratio, tie = _cmp(best["bw-fista"], best["fb-gvi"])
            w = "tie†" if tie else ("BW-FISTA" if ratio < 1 else "FB-GVI")
            row.append(w)
            found.append(dict(B=B, winner=w))
        rows.append(row)
    if not rows:
        return "", []
    header = ["oracle calls $mK$"] + [f"best {LABEL[m]}" for m in methods]
    if "bw-fista" in methods and "fb-gvi" in methods:
        header.append("winner")
    out = ["", "### 4.3 Equal oracle budget (tuned step)", "",
           "For every budget $mK$ reached by at least two batch sizes, the best configuration "
           "of each method by last-iterate gap (" + ("exact expectation" if any(
               "exact_gap" in r for r in summ) else "mean over the held-out seeds") + ").", "",
           _tab(header, rows)]
    return "\n".join(out), found


def _rates(cfg, res, facts) -> tuple[str, list]:
    summ = res["summary"]
    stoch = cfg["oracle"] == "stoch"
    batches = [int(b) for b in cfg["batches"]] if stoch else [0]
    Ks = sorted(int(k) for k in cfg["horizons"])
    upper = [k for k in Ks if k >= Ks[len(Ks) // 2]] if len(Ks) >= 3 else Ks
    det_sc = (not stoch) and facts["alpha"] > 0
    rows, found = [], []
    for regime in cfg["regimes"]:
        for meth in cfg["methods"]:
            for m in batches:
                rs = sorted([r for r in summ if (r["regime"], r["method"], r["m"]) ==
                             (regime, meth, m)], key=lambda r: r["K"])
                if not rs:
                    continue
                K = [r["K"] for r in rs]
                g = [_val(r) for r in rs]
                fl = _floor_of(rs[0])
                s_all, n_all = _slope(K, g, fl)
                ku = [k for k in K if k in upper]
                gu = [_val(r) for r in rs if r["K"] in upper]
                s_up, n_up = _slope(ku, gu, fl)
                row = [regime, LABEL[meth]] + ([m] if stoch else [])
                row += [f"{_f(s_all)} ({n_all})", f"{_f(s_up)} ({n_up})"]
                if regime == "theory":
                    bnd = [r.get("theory_bound", float("nan")) for r in rs]
                    s_b, n_b = _slope(K, bnd, 0.0)
                    row.append(f"{_f(s_b)} [{rs[0].get('theory_metric', '')}]")
                else:
                    row.append("")
                if det_sc:
                    rho, n_r = _linrate(K, g, fl)
                    h = rs[-1]["h"]
                    a = facts["alpha"]
                    if meth == "fb-gvi":
                        ref = f"1 − αh = {_f(1 - a * h, 4)}"
                    elif meth == "bw-fista":
                        ref = f"1 − √(αh) = {_f(1 - math.sqrt(a * h), 4)}"
                    else:
                        ref = "–"
                    row += [f"{_f(rho, 4)} ({n_r})", ref]
                rows.append(row)
                found.append(dict(regime=regime, method=meth, m=m, slope=s_all, slope_up=s_up))
    header = ["regime", "method"] + (["m"] if stoch else []) + [
        "slope, all K (points)", f"slope, K ≥ {upper[0]} (points)", "slope of the guarantee"]
    if det_sc:
        header += ["fitted factor ρ per iteration", "guarantee's factor at that step"]
    out = ["", "### 4.4 Rates", "",
           "Least-squares slopes of $\\log(\\text{gap})$ against $\\log K$, on "
           + ("the exact expectations" if any("exact_gap" in r for r in summ) else
              f"the held-out means (values below {_f(FLOOR)}, float64 rounding noise, are "
              "excluded)") + ". References: "
           "exact oracle, convex: $-2$ (Thm A, BW-FISTA) and $-1$ (Diao Thm 5.2, FB-GVI); "
           "stochastic, convex: $-1/2$ for both guarantees at their theory steps; stochastic, "
           "strongly convex: $\\approx -1$ (up to logarithms) for both."
           + (" With the exact oracle and $\\alpha > 0$ convergence is linear, so the last two "
              "columns fit $\\text{gap} \\approx C\\rho^K$ instead (the gap is quadratic in the "
              "distance, so $\\rho$ can be the square of the distance factor)." if det_sc else ""),
           "", _tab(header, rows)]
    return "\n".join(out), found


def _selection(cfg, res) -> tuple[str, dict]:
    sel = sorted(res["selection"], key=lambda s: (s["method"], s["m"], s["K"]))
    idx = _index(res["summary"], "regime", "method", "m", "K")
    stoch = cfg["oracle"] == "stoch"
    rows = []
    lower, upper = [], []
    for s in sel:
        r = idx.get(("tuned", s["method"], s["m"], s["K"]))
        held = r["gap_mean"] if r else float("nan")
        rows.append([LABEL[s["method"]]] + ([s["m"]] if stoch else []) +
                    [s["K"], f"{s['gamma_star']:.3g}" + (" †" if s.get("at_floor") else ""),
                     "lower" if s["at_lower_edge"] else ("upper" if s["at_upper_edge"] else ""),
                     s["stat_star"], held,
                     held / s["stat_star"] if s["stat_star"] > 0 else float("nan"),
                     s.get("seconds", float("nan"))])
        if s["at_lower_edge"]:
            lower.append(s)
        if s["at_upper_edge"]:
            upper.append(s)
    header = ["method"] + (["m"] if stoch else []) + [
        "K", "selected $hL$", "grid edge", f"tuning {cfg['tune_stat']}", "held-out mean",
        "held-out / tuning", "seconds"]
    out = ["", "### 4.5 Step selection", "",
           "A selected step at the **lower** edge means the grid is too narrow (extend "
           "`--gamma-min`); the **upper** edge is $h = 1/L$, the largest step any of the "
           "guarantees allows, so it is reported but expected with the exact oracle. "
           "`held-out / tuning` > 1 measures the optimism of selecting on the tuning seeds. "
           f"`†`: the selected step's tuning statistic is below {_f(FLOOR)}, so the selection is"
           " a choice among rounding-noise values (every such step reaches the float floor).",
           "",
           _tab(header, rows)]
    note = _quadrature_note(sel, stoch)
    if note:
        out += ["", note]
    return "\n".join(out), dict(lower=lower, upper=upper)


def _quadrature_note(sel, stoch) -> str:
    """Logistic runs: how far the Gauss--Legendre rule had to be refined (``quad_*`` fields)."""
    q = [s for s in sel if "quad_panels" in s]
    if not q:
        return ""
    refined = [s for s in q if s["quad_refits"] > 0]
    capped = [s for s in q if s["quad_capped"]]
    out = (f"**Quadrature.** The rule was refined in {len(refined)} of {len(q)} tasks (largest "
           f"marginal standard deviation {_f(max(s['quad_max_sd'] for s in q))}, largest rule "
           f"{max(s['quad_panels'] for s in q)} panels).")
    if capped:
        where = ", ".join(f"{LABEL[s['method']]} " + (f"m={s['m']} " if stoch else "")
                          + f"K={s['K']} (sd {_f(s['quad_max_sd'])})" for s in capped)
        out += (f" In {len(capped)} task(s) a run outgrew the largest rule allowed "
                f"({capped[0]['quad_panels']} panels, reach {_f(capped[0]['quad_panels'] / 6)}): "
                f"{where}. A rule used beyond its reach only smears the unit-width kink of the "
                "softplus; measured gap errors stay below $10^{-6}$ relative up to 1000 times "
                "the reach.")
    return out


def _checks(cfg, res) -> tuple[str, dict]:
    checks = res["checks"]
    stoch = cfg["oracle"] == "stoch"
    groups = defaultdict(list)
    for c in checks:
        groups[(c["method"], c["regime"], c["metric"], c["source"])].append(c)
    rows = []
    for (meth, reg, metric, src), cs in sorted(groups.items()):
        st = [c["status"] for c in cs]
        ratios = np.array([c["ratio"] for c in cs], dtype=float)
        j = int(np.nanargmax(ratios)) if np.isfinite(ratios).any() else 0
        worst = cs[j]
        rows.append([LABEL[meth], reg, METRIC.get(metric, metric), src, len(cs),
                     st.count("pass"), st.count("inconclusive") + st.count("unresolved"),
                     st.count("VIOLATION"),
                     f"{_f(ratios[j])} (" + (f"m={worst['m']}, " if stoch else "")
                     + f"K={worst['K']})", _f(float(np.nanmedian(ratios)))])
    n = len(checks)
    counts = {k: sum(c["status"] == k for c in checks) for k in ("pass", "inconclusive",
                                                                 "unresolved", "VIOLATION")}
    out = ["", "## 5. Theory checks", "",
           f"{n} checks: **{counts['pass']} pass, {counts['inconclusive']} inconclusive, "
           f"{counts['unresolved']} unresolved, {counts['VIOLATION']} violations.** `ratio` = "
           "measured / guaranteed (exact expectation on the quadratic: a float64 recursion on "
           "the errors, with no floor and a relative precision of about $K\\cdot 10^{-15}$ for "
           "FB-GVI and $K^2\\cdot 10^{-16}$ for BW-FISTA; deterministic value with the exact "
           "oracle; Monte Carlo mean otherwise). `unresolved`: a deterministic float64 value "
           "above a bound that lies"
           f" below {_f(FLOOR)}, where float64 cannot decide. A check exists only where the "
           "statement's step conditions hold at the evaluated step; tuned steps above a "
           "theorem's cap are not covered by it.", ""]
    if rows:
        out.append(_tab(["method", "regime", "quantity", "statement", "checks", "pass",
                         "inconcl. / unres.", "violation", "max ratio (at)", "median ratio"],
                        rows))
    bad = [c for c in checks if c["status"] != "pass"]
    if bad:
        out += ["", "Every check that did not pass:", "",
                _tab(["method", "regime", "m", "K", "$hL$", "quantity", "statement", "bound",
                      "measured", "MC se", "ratio", "status"],
                     [[LABEL[c["method"]], c["regime"], c["m"], c["K"], c["gamma"],
                       METRIC.get(c["metric"], c["metric"]), c["source"], c["bound"],
                       c["measured"], c["mc_se"], c["ratio"], c["status"]] for c in bad])]
    tuned_cov = defaultdict(set)
    for c in checks:
        if c["regime"] == "tuned":
            tuned_cov[c["method"]].add((c["m"], c["K"]))
    n_tuned = defaultdict(int)
    for r in res["summary"]:
        if r["regime"] == "tuned":
            n_tuned[r["method"]] += 1
    return "\n".join(out), dict(counts=counts, n=n, groups=groups, bad=bad,
                                tuned_cov={k: len(v) for k, v in tuned_cov.items()},
                                n_tuned=dict(n_tuned))


def _sanity(cfg, res) -> tuple[str, dict]:
    rows = [r for r in res["summary"] if "exact_gap" in r]
    if not rows:
        return "", {}
    stoch = cfg["oracle"] == "stoch"
    zs, listed, n_float = [], [], 0
    for r in rows:
        if stoch:
            n = r["gap_n"]
            sd = r["exact_gap_sd"]
            if sd > 0 and n > 0 and np.isfinite(r["gap_mean"]):
                se = sd / math.sqrt(n)
                fl = float_resolution(r["K"]) * abs(r["exact_gap"])
                n_float += fl > se
                z = (r["gap_mean"] - r["exact_gap"]) / math.hypot(se, fl)
                zs.append(abs(z))
                if abs(z) > Z_WARN:
                    listed.append([LABEL[r["method"]], r["regime"], r["m"], r["K"], r["gamma"],
                                   r["gap_mean"], r["exact_gap"], z])
        else:
            if r["exact_gap"] > FLOOR:
                rel = abs(r["gap_mean"] - r["exact_gap"]) / r["exact_gap"]
                zs.append(rel)
    out = ["", "## 6. Simulation sanity check (quadratic)", ""]
    if stoch:
        mz = max(zs) if zs else float("nan")
        out.append(f"Monte Carlo mean gap against its exact expectation over {len(zs)} "
                   f"(method, regime, m, K) cells: max $|z|$ = {_f(mz)} with $z = (\\bar g - "
                   "\\mathbb E g)/\\sqrt{\\mathrm{sd}(g)^2/n + (\\tau_K\\,\\mathbb E g)^2}$, the "
                   "exact standard deviation and the float64 resolution of the comparison "
                   f"$\\tau_K = 10^{{{math.log10(SIM_REL):.0f}}} + K^2\\varepsilon$, "
                   "$\\varepsilon = 2^{-52}$ (the "
                   "runs' evaluation of the gap, and the recursion's rounding, which grows like "
                   "$K$ and, under momentum, like $K^2$; see `exact_quadratic.py`). "
                   + (f"In {n_float} cells $\\tau_K\\,\\mathbb E g$ exceeds the standard error "
                      "(steps so small that the oracle noise is negligible): there the comparison "
                      "tests float64, not the Monte Carlo. "
                      if n_float else "")
                   + "The gap is skewed, so $|z|$ of 3–4 is unremarkable at $n \\le 16$"
                   + ("; cells above 4:" if listed else "; none above 4."))
        if listed:
            out += ["", _tab(["method", "regime", "m", "K", "$hL$", "MC mean", "exact", "z"],
                             listed)]
        return "\n".join(out), dict(max_z=mz, listed=listed, n_float=n_float)
    mr = max(zs) if zs else float("nan")
    out.append(f"Deterministic runs against the exact recursion: max relative difference "
               f"{_f(mr)} over {len(zs)} cells with gap > {_f(FLOOR)}.")
    return "\n".join(out), dict(max_rel=mr)


def _findings(cfg, facts, res, tabs, budget, rates, selection, checks, sanity) -> str:
    out = ["", "## 7. Findings (extracted automatically)", ""]
    b = []
    c = checks["counts"]
    if checks["n"] == 0:
        b.append("No theory statement covers these runs, so nothing was checked"
                 + (" (momentum modulus above the problem's $\\alpha$)." if
                    cfg.get("alpha_mom") is not None and cfg["alpha_mom"] > facts["alpha"]
                    else "."))
    elif c["VIOLATION"]:
        b.append(f"**{c['VIOLATION']} theory check(s) violated** — see Section 5.")
    else:
        b.append(f"No theory check is violated: {c['pass']}/{checks['n']} pass"
                 + (f", {c['inconclusive']} inconclusive within 3 standard errors" if
                    c["inconclusive"] else "")
                 + (f", {c['unresolved']} unresolved (bound below the float64 resolution)" if
                    c["unresolved"] else "") + ".")
    for (meth, reg, metric, src), cs in sorted(checks["groups"].items()):
        if reg != "theory":
            continue
        r = np.array([x["ratio"] for x in cs], dtype=float)
        r = r[np.isfinite(r) & (r > 0)]
        if len(r):
            b.append(f"{LABEL[meth]}, theory step, {METRIC.get(metric, metric)} vs {src}: "
                     f"measured/guaranteed in [{_f(r.min())}, {_f(r.max())}]"
                     + (f" — conservative by a factor {_f(1 / r.max())} or more."
                        if r.max() < 0.5 else "."))
    init = {"gap": facts["gap0"], "min_gap": facts["gap0"], "w2sq": facts["W0sq"],
            "lift_dist2": facts["R2"]}
    for (meth, reg, metric, src), cs in sorted(checks["groups"].items()):
        vac = [x for x in cs if x["bound"] >= 0.99 * init.get(metric, float("inf"))]
        if vac:
            b.append(f"{LABEL[meth]}, {reg} step: the {src} guarantee on "
                     f"{METRIC.get(metric, metric)} is (near-)vacuous — at least 99% of its value"
                     f" at $\\mu_0$ ({_f(init[metric])}) — in {len(vac)}/{len(cs)} cells.")
    for meth in cfg["methods"]:
        rs = [r for r in res["summary"] if r["regime"] == "theory" and r["method"] == meth]
        stuck = [r for r in rs if np.isfinite(r["gap_mean"])
                 and r["gap_mean"] >= 0.9 * facts["gap0"]]
        if rs and stuck:
            g = max(r["gamma"] for r in stuck)
            b.append(f"{LABEL[meth]}, theory step: no progress in {len(stuck)}/{len(rs)} cells — "
                     f"the prescribed step ($hL \\le {_f(g)}$ there) is so small that the mean "
                     f"gap stays within 10% of $\\mathcal F(\\mu_0) - \\mathcal F^\\star = "
                     f"{_f(facts['gap0'])}$.")
    over = cfg.get("alpha_mom") is not None and cfg["alpha_mom"] > facts["alpha"]
    for k, v in checks["n_tuned"].items():
        cov = checks["tuned_cov"].get(k, 0)
        if k == "bw-fista" and over:
            continue                                   # said above: no statement at all
        if cov < v:
            b.append(f"{LABEL[k]}, tuned step: a guarantee applies in {cov}/{v} cells; in the "
                     "others the selected step exceeds every applicable theorem's step cap.")
    cells = tabs.get("cells", [])
    if cells:
        bw = [x for x in cells if np.isfinite(x["ratio"]) and x["ratio"] < 1]
        fb = [x for x in cells if np.isfinite(x["ratio"]) and x["ratio"] >= 1]
        ties = [x for x in cells if x.get("tie")]
        stoch = cfg["oracle"] == "stoch"
        exact = any("exact_gap" in r for r in res["summary"])
        fmt = (lambda x: f"(m={x['m']}, K={x['K']})") if stoch else (lambda x: f"K={x['K']}")
        b.append("Tuned steps: BW-FISTA has the smaller "
                 + ("expected" if exact else "mean") + f" last-iterate gap in {len(bw)}/"
                 f"{len(cells)} cells" + (f"; FB-GVI wins at {', '.join(fmt(x) for x in fb)}"
                                          if fb else "")
                 + (f"; {len(ties)} tie(s) with both below the float64 resolution "
                    f"({', '.join(fmt(x) for x in ties)})" if ties else "") + ".")
        if stoch:
            sig_bw = [x for x in cells if x.get("sig") and x["paired"] < 1]
            sig_fb = [x for x in cells if x.get("sig") and x["paired"] >= 1]
            b.append(f"Paired over the shared seeds, the difference is significant (2 se) in "
                     f"{len(sig_bw)} cells in favour of BW-FISTA and {len(sig_fb)} in favour of "
                     "FB-GVI" + (f" ({', '.join(fmt(x) for x in sig_fb)})" if sig_fb else "")
                     + ".")
        big = [x for x in bw if x["ratio"] > 0]
        if big:
            j = min(big, key=lambda x: x["ratio"])
            b.append(f"Largest BW-FISTA advantage (tuned): gap ratio {_f(j['ratio'])} at "
                     f"{fmt(j)}.")
    nf = tabs.get("noise_free") or []
    if nf:
        stoch = cfg["oracle"] == "stoch"
        fmt = (lambda x: f"(m={x['m']}, K={x['K']})") if stoch else (lambda x: f"K={x['K']}")
        fbw = [x for x in nf if x["ratio"] >= 1]
        b.append(f"Noise-free tuning (best expected gap over the grid): BW-FISTA is better in "
                 f"{len(nf) - len(fbw)}/{len(nf)} cells"
                 + (f"; FB-GVI at {', '.join(fmt(x) for x in fbw)}" if fbw else "") + ".")
    if budget:
        w = [x for x in budget if x["winner"] == "BW-FISTA"]
        t = [x for x in budget if x["winner"].startswith("tie")]
        b.append(f"At equal oracle budget $mK$ (best batch size per method), BW-FISTA wins "
                 f"{len(w)}/{len(budget)} budgets" + (f" ({len(t)} ties)" if t else "") + ".")
    sl = [x for x in rates if x["regime"] == "tuned" and np.isfinite(x["slope_up"])]
    if sl:
        txt = "; ".join(f"{LABEL[x['method']]}" + (f" m={x['m']}" if cfg['oracle'] == 'stoch'
                                                   else "") + f" {_f(x['slope_up'])}" for x in sl)
        b.append(f"Log-log slopes of the tuned gap over the upper half of the horizons: "
                 f"{txt}.")
    fl = [s_ for s_ in res["selection"] if s_.get("at_floor")]
    if fl:
        b.append(f"{len(fl)} tuned step(s) were selected among values below the float64 "
                 "resolution (several steps reach the floor; the choice among them is noise): "
                 + ", ".join(f"{LABEL[s_['method']]} "
                             + (f"(m={s_['m']}, K={s_['K']})" if cfg["oracle"] == "stoch"
                                else f"K={s_['K']}") for s_ in fl) + ".")
    if selection["lower"]:
        b.append("Tuned step at the **lower** grid edge (extend `--gamma-min`): "
                 + ", ".join(f"{LABEL[s['method']]} (m={s['m']}, K={s['K']})"
                             for s in selection["lower"]) + ".")
    notes = sorted({(r["method"], r.get("theory_note")) for r in res["summary"]
                    if r["regime"] == "theory" and r.get("theory_note")})
    for meth, note in notes:
        b.append(f"{LABEL[meth]} theory step: {note}.")
    div = [r for r in res["eval"] if r["diverged"]]
    if div:
        b.append(f"{len(div)} held-out run(s) diverged (state above the cap): "
                 + ", ".join(sorted({f"{LABEL[r['method']]} {r['regime']} (m={r['m']}, "
                                     f"K={r['K']})" for r in div})) + ".")
    if sanity.get("listed"):
        b.append(f"{len(sanity['listed'])} Monte Carlo means deviate from the exact expectation "
                 f"by more than {Z_WARN} standard errors (Section 6).")
    out += [f"* {x}" for x in b]
    return "\n".join(out)


def _figures(made) -> str:
    if not made:
        return ""
    cap = {"gap_tuned": "last-iterate gap with the tuned step, against the horizon",
           "w2sq_tuned": "last-iterate $W_2^2$ with the tuned step",
           "gap_theory": "last-iterate gap with the theory step, and the guarantees at that step",
           "steps": "selected (filled) and prescribed (hollow) steps",
           "bound_ratio": "measured / guaranteed at the theory step (below 1: the guarantee "
                          "holds)",
           "gap_vs_calls_tuned": "gap against the oracle budget $mK$, all batch sizes"}
    out = ["", "## 8. Figures", "",
           "Hue and line style = method (BW-FISTA blue solid, FB-GVI orange dashed); lightness "
           "= batch size; grey dotted = guarantees. Markers: means over the held-out seeds; "
           "whiskers: interquartile range. PDFs next to the PNGs.", ""]
    for name in made:
        key = next((k for k in sorted(cap, key=len, reverse=True) if name.startswith(k)), name)
        out += [f"**{name}** — {cap.get(key, '')}", "", f"![{name}](figures/{name}.png)", ""]
    return "\n".join(out)


# ===========================================================================
def build(out_dir, figures: bool = True) -> Path:
    out = Path(out_dir)
    res_path = out / "results.json"
    if not res_path.exists():
        raise FileNotFoundError(
            f"{res_path} does not exist: the run did not finish. Rerun the same `run` command;"
            " finished tasks are cached in cache/.")
    meta = json.loads((out / "config.json").read_text())
    prob = json.loads((out / "problem.json").read_text())
    res = json.loads(res_path.read_text())
    cfg, facts = meta["config"], prob["facts"]
    made = []
    if figures:
        from . import plots
        made = plots.make_all(res, cfg, facts, out / "figures")

    tabs_txt, tabs = _results_tables(cfg, res)
    nf_txt, nf = _noise_free(cfg, res)
    if nf_txt:
        tabs_txt = tabs_txt.replace("\n\n### 4.2 Theory step",
                                    "\n" + nf_txt + "\n\n### 4.2 Theory step")
        if "### 4.2 Theory step" not in tabs_txt:
            tabs_txt += "\n" + nf_txt
    tabs["noise_free"] = nf
    budget_txt, budget = _budget(cfg, res)
    rates_txt, rates = _rates(cfg, res, facts)
    sel_txt, selection = _selection(cfg, res)
    chk_txt, checks = _checks(cfg, res)
    san_txt, sanity = _sanity(cfg, res)
    stoch = cfg["oracle"] == "stoch"
    head = [f"# vi_bench — {facts['name']}, {'stochastic' if stoch else 'exact'} oracle",
            "",
            f"Preset `{meta.get('preset', '?')}`, config digest `{meta.get('digest', '?')}`, "
            f"constants `{cfg['constants']}`, master seed "
            f"{cfg['master_seed']}. Run {meta.get('started', '?')} → {meta.get('finished', '?')}"
            f" ({_f(meta.get('seconds', float('nan')))} s). Command: "
            f"`python -m vi_bench {' '.join(meta.get('argv', []))}`. Report built "
            f"{time.strftime('%Y-%m-%d %H:%M:%S')}. Raw rows: `tuning.csv`, `selection.csv`, "
            "`eval.csv`, `summary.csv`, `checks.csv`; constants and theory steps: "
            "`problem.json`.", ""]
    parts = ["\n".join(head), _setting(cfg, facts), _oracle(cfg, prob), _methods(cfg, facts),
             _protocol(cfg), tabs_txt, budget_txt, rates_txt, sel_txt, chk_txt, san_txt,
             _findings(cfg, facts, res, tabs, budget, rates, selection, checks, sanity),
             _figures(made)]
    path = out / "report.md"
    path.write_text("\n\n".join(p.strip("\n") for p in parts if p) + "\n")
    return path
