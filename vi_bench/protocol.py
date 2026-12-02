r"""The per-horizon *fresh-run* protocol.

For every method, batch size ``m`` (stochastic oracle) and horizon ``K``:

1. **Tuning.**  Every step ``h = gamma/L`` of the grid is run on ``n_tune`` seeds, each run a
   fresh run of exactly ``K`` iterations from ``mu_0`` (stream key ``(tune, m, K, seed)``;
   common random numbers across the grid).  The step with the smallest mean (or median)
   last-iterate gap ``F(mu_K) - F*`` is selected; a diverged run counts as ``+inf``.
2. **Held-out evaluation.**  The selected step ("tuned") and the step prescribed by the theory
   ("theory": Thm A/B for BW-FISTA, Diao et al. for FB-GVI) are each run on ``n_eval`` fresh
   seeds (key ``(eval, m, K, seed)``, disjoint from tuning; shared by both regimes and both
   methods), again exactly ``K`` iterations from ``mu_0``.  Only the last iterate is reported.
3. **Theory check.**  Every guarantee that applies to the evaluated ``(method, K, h)`` is
   compared with the measured quantity -- exactly on the quadratic (closed-form expectations),
   with a Monte Carlo confidence bound on the logistic problem.

With the exact oracle there is no randomness: one run per step and horizon.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from . import algorithms as AL
from . import rng as RNG
from . import theory as TH

REGIMES = ("tuned", "theory")

#  Smallest gap / squared distance that float64 runs resolve on these problems: long exact-oracle
#  runs plateau at 1e-29..4e-26 (rounding of the iterates, amplified by the contraction), and the
#  logistic evaluator returns +-1e-28 at the optimum.  Below RESOLUTION a simulated value is
#  rounding noise: comparisons treat it as a tie, rate fits drop it, and a deterministic check
#  whose bound lies below it is "unresolved" rather than violated.  The quadratic's exact
#  recursion (exact_quadratic.py) has no such floor.
RESOLUTION = 1e-20


def default_gammas(lo: float = 1e-4, n_per_decade: int = 4) -> tuple:
    """Log grid of ``h L`` from ``lo`` to 1, ``n_per_decade`` points per decade."""
    n = int(round(-math.log10(lo) * n_per_decade)) + 1
    return tuple(float(x) for x in np.geomspace(lo, 1.0, n))


@dataclass
class Config:
    problem: str = "quadratic"
    problem_kw: dict = field(default_factory=dict)
    oracle: str = "stoch"                       # "det" | "stoch"
    batches: tuple = (1, 10, 100)
    methods: tuple = ("bw-fista", "fb-gvi")
    horizons: tuple = (10, 20, 50, 100, 200, 500, 1000)
    gammas: tuple = field(default_factory=default_gammas)
    n_tune: int = 8
    n_eval: int = 16
    tune_stat: str = "mean"                     # "mean" | "median"
    theory: str = "conference"                  # the paper's Thm B (fixed; part of the digest)
    constants: str = "manuscript"               # "manuscript" | "sharp"
    master_seed: int = 0
    regimes: tuple = REGIMES
    n_track: int = 40                           # tracked iterations for best-iterate checks
    alpha_mom: float | None = None              # override of the modulus in the momentum
    cap: float = 1e8                            # divergence threshold on the state

    def validate(self):
        if self.oracle not in ("det", "stoch"):
            raise ValueError("oracle must be 'det' or 'stoch'")
        if self.tune_stat not in ("mean", "median"):
            raise ValueError("tune_stat must be 'mean' or 'median'")
        if self.theory != "conference":
            raise ValueError("theory must be 'conference' (the paper's Thm B)")
        if self.constants not in TH.CONSTANT_VARIANTS:
            raise ValueError(f"constants must be one of {TH.CONSTANT_VARIANTS}")
        for meth in self.methods:
            if meth not in AL.METHODS:
                raise ValueError(f"unknown method {meth!r}")
        if any(g <= 0 for g in self.gammas):
            raise ValueError("step grid must be positive")
        if any(int(K) < 1 for K in self.horizons):
            raise ValueError("horizons must be >= 1")
        if self.oracle == "stoch" and (not self.batches or any(int(b) < 1 for b in self.batches)):
            raise ValueError("stochastic runs need batch sizes >= 1")
        for r in self.regimes:
            if r not in REGIMES:
                raise ValueError(f"unknown regime {r!r}")
        return self

    def as_dict(self):
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    def digest(self) -> str:
        return hashlib.sha1(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()[:12]

    @property
    def stoch(self):
        return self.oracle == "stoch"

    def batch_list(self):
        return [int(b) for b in self.batches] if self.stoch else [None]


# ===========================================================================
_COMPUTE_MODULES = ("algorithms.py", "exact_quadratic.py", "linalg.py", "problems.py",
                    "protocol.py", "rng.py", "theory.py", "weights.py")


def code_digest() -> str:
    r"""Hash of the bytes of every module that produces numbers (any edit, comments included,
    changes it): a cached task is reused only if both the configuration and this code are
    unchanged."""
    hs = hashlib.sha1()
    here = Path(__file__).resolve().parent
    for name in _COMPUTE_MODULES:
        hs.update(name.encode())
        hs.update((here / name).read_bytes())
    return hs.hexdigest()[:12]


def _track_points(K: int, n: int) -> np.ndarray:
    """About ``n`` log-spaced iterations in ``[1, K]``, and ``K``: where FB-GVI's best iterate is
    tracked."""
    pts = np.unique(np.round(np.geomspace(1, K, max(2, n))).astype(int))
    return np.unique(np.concatenate([pts, [K]]))


def _stat(G: np.ndarray, how: str) -> np.ndarray:
    """The tuning statistic of every grid step (a row of ``G``, one column per seed)."""
    with np.errstate(invalid="ignore"):
        if how == "mean":
            v = np.mean(G, axis=1)
        else:
            v = np.median(G, axis=1)
    return np.where(np.isnan(v), np.inf, v)


def _summ(x: np.ndarray) -> dict:
    """Summary of one cell's runs; ``mean = inf`` if any run diverged."""
    x = np.asarray(x, dtype=float)
    fin = np.isfinite(x)
    n = len(x)
    out = dict(n=n, n_div=int((~fin).sum()))
    if fin.all() and n > 0:
        out.update(mean=float(x.mean()), median=float(np.median(x)),
                   q25=float(np.quantile(x, 0.25)), q75=float(np.quantile(x, 0.75)),
                   se=float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
                   min=float(x.min()), max=float(x.max()))
    else:
        out.update(mean=float("inf"), median=float(np.median(x)) if n else float("nan"),
                   q25=float("nan"), q75=float("nan"), se=float("nan"),
                   min=float(np.nanmin(np.where(fin, x, np.nan))) if fin.any() else float("nan"),
                   max=float("inf"))
    return out


def check_status(measured: float, bound: float, kind: str, se: float = 0.0) -> str:
    r"""Verdict of one theory check.

    ``kind="exact"``: an exact expectation (quadratic recursion: relative precision ~``K 1e-15``,
    ``K^2 1e-16`` under momentum, see ``exact_quadratic.py``; the ``1e-9`` tolerance absorbs the
    bound's own rounding, so beyond ``K ~ 3000`` a BW-FISTA verdict needs a margin above the
    recursion's precision -- the report lists every ratio);
    ``"det"``: a float64 value of a deterministic run; ``"mc"``: a Monte Carlo mean with standard
    error ``se`` (``inconclusive`` when only ``mean - 3 se`` is below the bound)."""
    if kind == "exact":
        return "pass" if measured <= bound * (1 + 1e-9) else "VIOLATION"
    if kind == "det":
        if measured <= bound * (1 + 1e-9):
            return "pass"
        if bound < RESOLUTION and measured <= RESOLUTION:
            return "unresolved"
        return "VIOLATION"
    if not np.isfinite(measured):
        return "VIOLATION"
    if measured <= bound:
        return "pass"
    if measured - 3 * se <= bound:
        return "inconclusive"
    return "VIOLATION"


def momentum_consts(method: str, c: TH.Consts, alpha_mom: float | None):
    r"""``(constants, note)`` of the statements that cover the algorithm actually run.

    BW-FISTA run with momentum modulus ``a' = alpha_mom`` (``q = a' h``) is covered by the
    theorems with ``alpha = a'`` when ``a' <= alpha`` (an ``alpha``-strongly convex objective is
    ``a'``-strongly convex), and by none when ``a' > alpha`` (then ``constants`` is ``None``)."""
    if method != "bw-fista" or alpha_mom is None:
        return c, ""
    if alpha_mom <= c.alpha * (1 + 1e-12):
        return replace(c, alpha=float(alpha_mom)), ""
    return None, (f"momentum modulus {alpha_mom:g} > alpha = {c.alpha:g}: no guarantee covers "
                  "this run; theory step of the problem's alpha shown for reference")


def theory_step_for(method: str, c: TH.Consts, K: int) -> TH.TheoryStep:
    """The theory step of ``method`` at horizon ``K`` (``bw-fista-q0`` uses ``alpha = 0``)."""
    if method == "fb-gvi":
        return TH.fb_theory_step(c, K)
    if method == "bw-fista-q0":
        return TH.bw_theory_step(replace(c, alpha=0.0), K)
    return TH.bw_theory_step(c, K)


def run_task(problem, facts: dict, cfg: Config, method: str, m, K: int) -> dict:
    """Tuning + held-out evaluation + theory check for one ``(method, m, K)``."""
    t0 = time.time()
    if hasattr(problem, "reset_quadrature"):
        #  a refined rule would otherwise carry over to the next task with --jobs 1 (each
        #  parallel task starts from a fresh copy of the problem)
        problem.reset_quadrature()
    stoch = cfg.stoch
    L = problem.L
    gam = np.asarray(cfg.gammas, dtype=float)
    J = len(gam)
    c = TH.make_consts(facts, m if stoch else None, cfg.constants)
    kw = dict(alpha_mom=cfg.alpha_mom, cap=cfg.cap)
    tag = dict(method=method, m=(m if stoch else 0), K=int(K))

    # ---------------------------------------------------------------- tuning
    if stoch:
        S = int(cfg.n_tune)
        gens = RNG.streams(cfg.master_seed, "tune", m, K, S)
        res = AL.run(problem, method, np.repeat(gam / L, S), K, oracle="stoch", m=m, gens=gens,
                     seed_index=np.tile(np.arange(S), J), **kw)
    else:
        S = 1
        res = AL.run(problem, method, gam / L, K, **kw)
    ev = AL.evaluate(problem, res)
    G = ev["gap"].reshape(J, S)
    stat = _stat(G, cfg.tune_stat)
    j_star = int(np.argmin(stat))
    tuning_rows = []
    for j in range(J):
        for s in range(S):
            r = j * S + s
            tuning_rows.append(dict(**tag, gamma=float(gam[j]), h=float(gam[j] / L), seed=s,
                                    gap=float(ev["gap"][r]), w2sq=float(ev["w2sq"][r]),
                                    lift_dist2=float(ev["lift_dist2"][r]),
                                    diverged=bool(ev["diverged"][r]),
                                    iters=int(res.iters[r])))
    selection = dict(**tag, j_star=j_star, gamma_star=float(gam[j_star]),
                     h_star=float(gam[j_star] / L), stat=cfg.tune_stat,
                     stat_star=float(stat[j_star]),
                     at_lower_edge=bool(j_star == 0), at_upper_edge=bool(j_star == J - 1),
                     at_floor=bool(stat[j_star] < RESOLUTION),
                     n_at_floor=int(np.sum(stat < RESOLUTION)),
                     n_div_star=int(np.sum(~np.isfinite(G[j_star]))),
                     stats=[float(v) for v in stat])

    #  quadratic: the noise-free counterpart of the selection (exact expectation over the grid)
    if problem.name == "quadratic":
        from . import exact_quadratic as EX
        with np.errstate(over="ignore", invalid="ignore"):
            eg = EX.expected(problem, method, gam / L, K, m if stoch else None,
                             alpha_mom=cfg.alpha_mom)["gap"][0]
        eg = np.where(np.isfinite(eg), eg, np.inf)
        je = int(np.argmin(eg))
        selection.update(exact_grid=[float(v) for v in eg], j_exact=je,
                         gamma_exact=float(gam[je]), exact_best=float(eg[je]),
                         exact_at_selected=float(eg[j_star]))

    # ---------------------------------------------------------------- evaluation
    steps = {}
    cm, mnote = momentum_consts(method, c, cfg.alpha_mom)
    th = theory_step_for(method, cm if cm is not None else c, K)
    if mnote:
        th = replace(th, note=(th.note + "; " if th.note else "") + mnote)
    for reg in cfg.regimes:
        steps[reg] = float(gam[j_star] / L) if reg == "tuned" else float(th.h)
    regs = list(steps)
    hs = np.array([steps[r] for r in regs])
    track = None
    if stoch and method == "fb-gvi" and problem.alpha == 0:
        track = _track_points(K, cfg.n_track)               # Diao Thm 5.7 is best-iterate
    if stoch:
        Se = int(cfg.n_eval)
        gens = RNG.streams(cfg.master_seed, "eval", m, K, Se)
        res = AL.run(problem, method, np.repeat(hs, Se), K, oracle="stoch", m=m, gens=gens,
                     seed_index=np.tile(np.arange(Se), len(regs)), track_k=track, **kw)
    else:
        Se = 1
        res = AL.run(problem, method, hs, K, track_k=track, **kw)
    ev = AL.evaluate(problem, res)
    exact = None
    if problem.name == "quadratic":
        from . import exact_quadratic as EX
        exact = EX.expected(problem, method, hs, K, m if stoch else None, alpha_mom=cfg.alpha_mom)

    eval_rows, summary_rows, check_rows = [], [], []
    calls = (m if stoch else 1) * K
    for i, reg in enumerate(regs):
        sl = slice(i * Se, (i + 1) * Se)
        h = float(hs[i])
        for s in range(Se):
            r = i * Se + s
            row = dict(regime=reg, **tag, h=h, gamma=h * L, seed=s, gap=float(ev["gap"][r]),
                       w2sq=float(ev["w2sq"][r]), lift_dist2=float(ev["lift_dist2"][r]),
                       diverged=bool(ev["diverged"][r]), iters=int(res.iters[r]),
                       oracle_calls=calls)
            if "min_tracked_gap" in ev:
                row["min_tracked_gap"] = float(ev["min_tracked_gap"][r])
            eval_rows.append(row)
        sg, sw, sdist = _summ(ev["gap"][sl]), _summ(ev["w2sq"][sl]), _summ(ev["lift_dist2"][sl])
        srow = dict(regime=reg, **tag, h=h, gamma=h * L, oracle_calls=calls,
                    **{f"gap_{k}": v for k, v in sg.items()},
                    **{f"w2sq_{k}": v for k, v in sw.items() if k not in ("n", "n_div")},
                    lift_dist2_mean=sdist["mean"])
        if "min_tracked_gap" in ev:
            srow["min_gap_mean"] = _summ(ev["min_tracked_gap"][sl])["mean"]
            srow["min_gap_se"] = _summ(ev["min_tracked_gap"][sl])["se"]
        if exact is not None:
            srow.update(exact_gap=float(exact["gap"][0, i]),
                        exact_gap_sd=float(math.sqrt(max(exact["var_gap"][0, i], 0.0))),
                        exact_w2sq=float(exact["w2sq"][0, i]))
        if reg == "theory":
            srow.update(theory_source=th.source, theory_metric=th.metric,
                        theory_bound=th.bound, theory_note=th.note, theory_cap=th.cap)
        summary_rows.append(srow)

        # ------------------------------------------------------------ theory check
        applicable = TH.bound_at(method, cm, K, h) if cm is not None else {}
        for metric, (bound, source) in applicable.items():
            if metric == "min_gap":
                if "min_tracked_gap" not in ev:
                    continue
                vals = ev["min_tracked_gap"][sl]
            else:
                vals = ev[metric][sl]
            sm = _summ(vals)
            ex_val = None
            if exact is not None and metric in ("gap", "w2sq", "lift_dist2"):
                ex_val = float(exact["gap" if metric == "gap" else "w2sq"][0, i])
            if ex_val is not None:
                measured, kind = ex_val, "exact expectation"
                status = check_status(measured, bound, "exact")
            elif not stoch:
                measured, kind = sm["mean"], "deterministic value"
                status = check_status(measured, bound, "det")
            else:
                measured, kind = sm["mean"], f"Monte Carlo mean (n={sm['n']})"
                status = check_status(measured, bound, "mc", sm["se"])
            check_rows.append(dict(regime=reg, **tag, h=h, gamma=h * L, metric=metric,
                                   source=source, bound=float(bound), measured=float(measured),
                                   measured_kind=kind, mc_mean=sm["mean"], mc_se=sm["se"],
                                   ratio=float(measured / bound) if bound > 0 else float("nan"),
                                   status=status))
    if hasattr(problem, "quad_stats"):
        selection.update(problem.quad_stats())
    selection["seconds"] = time.time() - t0
    return dict(tuning=tuning_rows, selection=[selection], eval=eval_rows,
                summary=summary_rows, checks=check_rows)


def _worker(args):
    problem, facts, cfg, method, m, K = args
    return (method, m, K), run_task(problem, facts, cfg, method, m, K)


def tasks(cfg: Config):
    """Every ``(method, m, K)`` of a run."""
    out = []
    for method in cfg.methods:
        for m in cfg.batch_list():
            for K in cfg.horizons:
                out.append((method, m, int(K)))
    #  biggest first, for load balance
    cost = lambda t: t[2] * ((t[1] or 1) if cfg.stoch else 1)
    return sorted(out, key=cost, reverse=True)


def write_json(path: Path, obj):
    """Write ``obj`` as JSON through a temporary file and a rename, so that an interrupted write
    never leaves a partial file behind."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def read_json(path: Path):
    """The JSON in ``path``, or ``None`` if the file is missing or unreadable (cut short)."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def run_all(problem, cfg: Config, out_dir: Path, jobs: int = 1, force: bool = False,
            log=print) -> dict:
    r"""Run every task (cached per task in ``out_dir/cache``) and return the merged rows."""
    cfg.validate()
    out_dir = Path(out_dir)
    cache = out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    facts = problem.facts()
    digest = cfg.digest()
    code = code_digest()
    todo, merged = [], {}
    for t in tasks(cfg):
        blob = None if force else read_json(cache / f"{t[0]}_m{t[1] or 0}_K{t[2]}.json")
        if blob is not None and blob.get("digest") == digest and blob.get("code") == code:
            merged[t] = blob["result"]
            continue
        todo.append(t)
    log(f"[vi_bench] {len(merged)} task(s) cached, {len(todo)} to run with {jobs} job(s)")
    t_start = time.time()

    def save(t, result):
        write_json(cache / f"{t[0]}_m{t[1] or 0}_K{t[2]}.json",
                   dict(digest=digest, code=code, result=result))
        merged[t] = result
        sel = result["selection"][0]
        log(f"[vi_bench] {t[0]:12s} m={t[1] or '-':>5} K={t[2]:>6}  "
            f"gamma*={sel['gamma_star']:.2e}{' (edge)' if sel['at_lower_edge'] else ''}  "
            f"{sel['seconds']:.1f}s  (elapsed {time.time() - t_start:.0f}s)")

    if jobs > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_worker, (problem, facts, cfg, *t)): t for t in todo}
            for fu in as_completed(futs):
                t, result = fu.result()
                save(t, result)
    else:
        for t in todo:
            save(t, run_task(problem, facts, cfg, *t))

    rows = {k: [] for k in ("tuning", "selection", "eval", "summary", "checks")}
    for t in tasks(cfg)[::-1]:
        for k in rows:
            rows[k].extend(merged[t][k])
    order = lambda r: (r.get("method", ""), r.get("m", 0), r.get("K", 0), r.get("regime", ""))
    for k in rows:
        rows[k].sort(key=order)
    return rows
