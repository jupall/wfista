r"""The paper's panels, redrawn from finished runs (``python -m vi_bench paper RUN ...``).

For each problem the paper shows three panels of the optimality gap:

* ``<problem>_deterministic_last_only``: the exact-oracle trajectories of BW-FISTA (solid) and
  FB-GVI (dashed) at the step ``h = 1/L``, against the iteration;
* ``<problem>_stochastic_last_m<m>`` (``m = 1, 100``): the same two trajectories in grey, and the
  held-out mean last-iterate gap of fresh ``K``-iteration runs at the theory step (dotted) and at
  the tuned step (solid, markers), each with the 95% band ``mean +- 1.96 se``, against ``K``.

A deterministic run gives the first panel, a stochastic run one panel per batch size (all of
them).  Only BW-FISTA and FB-GVI are drawn.  Style: matplotlib's defaults, colours
``C0``/``C1``, ``figsize = (8.0, 4.7)``, constrained layout, the font sizes ``RC``, PNG at 220
dpi and PDF with a tight bounding box.

A run does not store trajectories, so they are recomputed at iteration 0, at 300 log-spaced
iterations up to the largest horizon, and at the horizons: exactly on the quadratic
(``exact_quadratic``), with the float64 solver on the logistic problem.  On a deterministic run
they are checked against the run's own ``h = 1/L`` values at every horizon.

Axis limits follow the data.  ``x`` spans the run's horizons.  ``y`` is shared by the panels of
a run: bottom, the decade below the lowest band (lowered by up to two decades if the legend
would hide a curve); top, 1.5 times the highest value, rounded up to 1, 2, 3 or 5 x 10^n.  The
deterministic panel stops at the float64 resolution ``RESOLUTION = 1e-20`` if a curve gets
there (it then leaves through the bottom of the axes), else at the decade below the lowest
value.
"""

from __future__ import annotations

import csv
import json
import math
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import algorithms as ALG
from . import exact_quadratic as EQ
from . import problems as PR
from .protocol import RESOLUTION

PAIR = ("bw-fista", "fb-gvi")
REGIMES = ("theory", "tuned")

#  the panels' style
NAME = {"bw-fista": "BW-FISTA", "fb-gvi": "FB-GVI"}
METHOD_COLOR = {"bw-fista": "C0", "fb-gvi": "C1"}
METHOD_STYLE = {"bw-fista": "-", "fb-gvi": "--"}
REGIME_STYLE = {"theory": ":", "tuned": "-"}
REGIME_LABEL = {"theory": r"$h_{\mathrm{theory}}$", "tuned": r"$h_{\mathrm{tuned}}$"}
#  font sizes for the paper's half-width panels; the legend's tight spacing lets place_legend
#  fit it without lowering the y-axis
RC = {"font.size": 14, "axes.labelsize": 16, "xtick.labelsize": 16, "ytick.labelsize": 16,
      "legend.fontsize": 13, "legend.labelspacing": 0.3, "legend.handlelength": 1.6,
      "legend.borderpad": 0.3, "legend.handletextpad": 0.5}
FIGSIZE = (8.0, 4.7)
DPI = 220
N_RECORDS = 300
Z95 = 1.96

#  a recomputed trajectory must agree with the run's own h = 1/L values to the relative
#  tolerance check_tolerance(K), plus RESOLUTION in absolute terms (float64 rounding near the
#  optimum).  The trajectory is one run, the run's values come from batched fresh runs, and
#  numpy's one-row product rounds differently from the batched one (cf. blocks.py).  Under
#  momentum the difference grows like K^2 eps: for BW-FISTA on the logistic problem at
#  kappa_loc = 1e4 it is 2.8 K^2 eps (6.1e-6) at K = 1e5, where a batched recomputation gives
#  the run's values.  Hence the K^2 term, with room to spare; a wrong problem shows up as an
#  O(1) difference at the first horizons.
CHECK_RTOL = 1e-6
CHECK_ROUND = 10.0
EPS = 2.0 ** -52


def check_tolerance(K: int) -> float:
    """Relative tolerance of :func:`check_curve` at horizon ``K``."""
    return CHECK_RTOL + CHECK_ROUND * K * K * EPS


@contextmanager
def paper_style():
    """matplotlib's defaults plus the font sizes ``RC``.

    ``vi_bench.plots`` changes the global ``rcParams`` when it is imported; this context resets
    them for its duration, so the figures look the same in any process.
    """
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.rcParams.update(RC)
        yield


# --------------------------------------------------------------------------- runs

def _num(x) -> float:
    return float(x) if x not in ("", None) else float("nan")


class Run:
    """A finished run directory: its configuration and ``summary.csv``."""

    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / "config.json").exists() or not (self.path / "summary.csv").exists():
            raise FileNotFoundError(f"{self.path} is not a finished vi_bench run "
                                    "(config.json and summary.csv are needed)")
        self.cfg = json.loads((self.path / "config.json").read_text())["config"]
        with open(self.path / "summary.csv") as f:
            self.rows = list(csv.DictReader(f))

    @property
    def det(self) -> bool:
        return self.cfg["oracle"] == "det"

    @property
    def methods(self) -> list[str]:
        return [m for m in PAIR if m in self.cfg["methods"]]

    @property
    def horizons(self) -> list[int]:
        return sorted({int(K) for K in self.cfg["horizons"]})

    def alpha_mom(self, method: str):
        return self.cfg.get("alpha_mom") if method == "bw-fista" else None

    def series(self, regime: str, method: str, m: int):
        """``(K, mean, se)`` of the held-out last-iterate gap, sorted by ``K``; None if absent."""
        sel = [r for r in self.rows
               if r["regime"] == regime and r["method"] == method and int(r["m"]) == m]
        if not sel:
            return None
        sel.sort(key=lambda r: int(r["K"]))
        return (np.array([int(r["K"]) for r in sel]),
                np.array([_num(r["gap_mean"]) for r in sel]),
                np.nan_to_num(np.array([_num(r["gap_se"]) for r in sel])))

    def unit_step_values(self, method: str) -> list[tuple[int, float]]:
        """Every value the run has at ``h = 1/L`` (both regimes; the exact expectation on the
        quadratic), as ``(K, value)``."""
        key = "exact_gap" if self.cfg["problem"] == "quadratic" else "gap_mean"
        return [(int(r["K"]), _num(r[key])) for r in self.rows
                if r["method"] == method and abs(_num(r["gamma"]) - 1.0) < 1e-12 and r.get(key)]


def problem_of(run: Run):
    return PR.make_problem(run.cfg["problem"], **run.cfg["problem_kw"])


def stem(cfg: dict) -> str:
    """``<problem>_<deterministic|stochastic>``, tagged with every non-default option."""
    tags = [cfg["problem"], "deterministic" if cfg["oracle"] == "det" else "stochastic"]
    if cfg.get("constants", "manuscript") != "manuscript":
        tags.append(cfg["constants"])
    if cfg.get("alpha_mom") is not None:
        tags.append("alphamom")
    if cfg.get("tune_stat", "mean") != "mean":
        tags.append(cfg["tune_stat"])
    return "_".join(tags)


def _check_companion(run: Run, comp: Run):
    keys = ("problem", "problem_kw", "oracle", "master_seed", "n_eval")
    bad = [k for k in keys if run.cfg.get(k) != comp.cfg.get(k)]
    if bad:
        raise ValueError(f"companion {comp.path} differs from {run.path} in: {', '.join(bad)}")


# --------------------------------------------------------------------------- trajectories

def records(K: int, horizons=(), n: int = N_RECORDS) -> np.ndarray:
    """Iteration 0, ``n`` log-spaced iterations up to ``K``, and ``horizons``."""
    ks = np.concatenate([[0.0], np.round(np.geomspace(1, K, n)),
                         np.asarray(list(horizons), dtype=float)])
    return np.unique(ks.astype(np.int64))


def exact_curve(problem, method: str, K: int, horizons=(), alpha_mom=None):
    """``(k, gap)`` of the exact-oracle run of ``method`` at ``h = 1/L``, at ``records``."""
    ks = records(K, horizons)
    h = 1.0 / problem.L
    if isinstance(problem, PR.QuadraticProblem):
        gap = EQ.expected(problem, method, h, K, None, ks=ks, alpha_mom=alpha_mom)["gap"][:, 0]
    else:
        gap = ALG.run(problem, method, h, K, oracle="det", track_k=ks,
                      alpha_mom=alpha_mom).track_gap[:, 0]
    return ks, gap


def check_curve(run: Run, method: str, curve) -> dict:
    """Largest deviation of a trajectory from the run's own ``h = 1/L`` values, against
    :func:`check_tolerance`."""
    g = dict(zip(curve[0].tolist(), curve[1]))
    pairs = [(K, v) for K, v in run.unit_step_values(method) if K in g]
    dev = [abs(g[K] - v) for K, v in pairs]
    ok = bool(pairs) and all(d <= check_tolerance(K) * abs(v) + RESOLUTION
                             for d, (K, v) in zip(dev, pairs))
    rel = [(d / abs(v), K) for d, (K, v) in zip(dev, pairs) if abs(v) > RESOLUTION]
    worst, k_worst = max(rel) if rel else (0.0, None)
    return dict(n=len(pairs), ok=ok, max_rel_above_resolution=worst, k_at_max=k_worst,
                tolerance_at_max=check_tolerance(k_worst) if k_worst is not None else None)


# --------------------------------------------------------------------------- figures

def _nice_up(x: float) -> float:
    e = math.floor(math.log10(x))
    for f in (1.0, 2.0, 3.0, 5.0, 10.0):
        if f * 10.0 ** e >= x * (1.0 - 1e-12):
            return f * 10.0 ** e
    return 10.0 ** (e + 1)


def stochastic_limits(curves: dict, panels: dict, xlim) -> tuple[float, float]:
    """``y``-limits shared by the panels: the decade below the lowest band, and 1.5 times the
    highest band or exact-oracle value inside ``xlim``, rounded up to 1, 2, 3 or 5 x 10^n."""
    lo, hi = math.inf, 0.0
    for series in panels.values():
        for K, mean, se in series.values():
            inside = (K >= xlim[0]) & (K <= xlim[1]) & np.isfinite(mean) & (mean > 0)
            if not inside.any():
                continue
            low = mean - Z95 * se
            low = np.where(low > 0, low, mean)
            lo = min(lo, float(low[inside].min()))
            hi = max(hi, float((mean + Z95 * se)[inside].max()))
    for k, gap in curves.values():
        first = gap[np.searchsorted(k, xlim[0])]
        if np.isfinite(first):
            hi = max(hi, float(first))
    if not (math.isfinite(lo) and hi > 0):
        raise ValueError("no finite positive value to plot")
    return 10.0 ** math.floor(math.log10(lo)), _nice_up(1.5 * hi)


def deterministic_bottom(curves: dict, floor: float = RESOLUTION) -> float:
    """Bottom of panel (a): ``floor`` if a curve gets there (it then leaves the axes), else the
    decade below the lowest value drawn."""
    vals = np.concatenate([np.asarray(g[1:], dtype=float) for _, g in curves.values()])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0 or vals.min() <= floor:
        return floor
    return max(floor, 10.0 ** math.floor(math.log10(vals.min())))


def _off_axis(y, bottom):
    """Values that log axes can draw: anything not above ``bottom`` goes below the axes."""
    y = np.asarray(y, dtype=float)
    return np.where(np.isfinite(y) & (y > bottom), y, bottom * 1e-3)


def _save(fig, path_stem: Path) -> list[Path]:
    files = [path_stem.with_name(path_stem.name + ".pdf"),
             path_stem.with_name(path_stem.name + ".png")]
    fig.savefig(files[1], dpi=DPI, bbox_inches="tight")
    fig.savefig(files[0], bbox_inches="tight")
    plt.close(fig)
    return files


#  what hiding a curve under the legend costs, per pixel of its length (bands: per pixel^2)
LEGEND_COST = {"tuned": 4.0, "trajectory": 4.0, "theory": 2.0, "exact": 1.0, "band": 0.02}
_BIN = 2.0          # px of the cost grid
_PULL = 0.1         # cost per px of distance to the nearest of the nine standard positions
_TWO_COLUMNS = 20.0  # two columns only if they hide at least this much less (weighted px)
#  if a legend still hides a theory or tuned curve, the shared y-axis of the run is extended
#  downwards by one decade, at most this many times
MAX_EXTRA_DECADES = 2


def place_legend(ax) -> dict:
    """The legend (inside the axes), where it hides the least data.

    matplotlib's ``loc="best"`` counts a curve once however much of it the legend covers, so on
    the denser panels it puts the legend over theory and tuned curves.  Here every curve is
    rasterised in display space and a position costs the length of each curve under the
    legend, weighted by ``LEGEND_COST`` (tuned 4, theory 2, exact-oracle reference 1), plus
    0.02 per px^2 of 95% band, plus ``_PULL`` per px of distance to the nearest standard position
    (the corners, edge midpoints and centre that ``"best"`` chooses from); the default padding to
    the axes is kept.  One column is used unless two columns (one per method, half the height)
    hide at least ``_TWO_COLUMNS`` less.  Returns the number of columns and the px of each kind
    of curve that the legend still covers.
    """
    fig = ax.figure
    leg = ax.legend(loc="upper left")
    fig.canvas.draw()
    ab = ax.get_window_extent()
    pad = (matplotlib.rcParams["legend.borderaxespad"] * leg.prop.get_size_in_points()
           * fig.dpi / 72.0)
    sizes = {1: leg.get_window_extent()}
    leg.remove()
    leg = ax.legend(loc="upper left", ncols=2)
    fig.canvas.draw()
    sizes[2] = leg.get_window_extent()
    leg.remove()
    nx, ny = max(1, int(ab.width / _BIN)), max(1, int(ab.height / _BIN))
    sx, sy = ab.width / nx, ab.height / ny
    grids = {}

    def deposit(role, pts, wts):
        i = np.floor((pts[:, 0] - ab.x0) / sx).astype(int)
        j = np.floor((pts[:, 1] - ab.y0) / sy).astype(int)
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        g = grids.setdefault(role, np.zeros((ny, nx)))
        np.add.at(g, (j[ok], i[ok]), wts[ok])

    for line in ax.get_lines():
        role = line.get_gid()
        if role not in LEGEND_COST:
            continue
        xy = ax.transData.transform(np.column_stack(line.get_data()).astype(float))
        xy = xy[np.all(np.isfinite(xy), axis=1)]
        if len(xy) < 2:
            continue
        seg = np.diff(xy, axis=0)
        length = np.hypot(seg[:, 0], seg[:, 1])
        n = np.maximum(1, np.ceil(length).astype(int))           # ~1 px samples
        idx = np.repeat(np.arange(len(seg)), n)
        t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 0.5) / np.repeat(n, n)
        deposit(role, xy[idx] + seg[idx] * t[:, None], np.repeat(length / n, n))
    centres = np.column_stack([g.ravel() for g in np.meshgrid(
        ab.x0 + (np.arange(nx) + 0.5) * sx, ab.y0 + (np.arange(ny) + 0.5) * sy)])
    for coll in ax.collections:
        if coll.get_gid() != "band":
            continue
        for path in coll.get_paths():
            verts = ax.transData.transform(path.vertices)
            verts = verts[np.all(np.isfinite(verts), axis=1)]
            if len(verts) >= 3:
                inside = matplotlib.path.Path(verts).contains_points(centres)
                deposit("band", centres[inside], np.full(inside.sum(), sx * sy))

    total = sum((LEGEND_COST[r] * g for r, g in grids.items()), np.zeros((ny, nx)))
    S = np.zeros((ny + 1, nx + 1))
    S[1:, 1:] = total.cumsum(0).cumsum(1)
    px, py = int(math.ceil(pad / sx)), int(math.ceil(pad / sy))

    def best(lb):
        """(data cost, x0, y0, width, height) of the cheapest position, in grid cells."""
        bw, bh = int(math.ceil(lb.width / sx)), int(math.ceil(lb.height / sy))
        xs, ys = np.arange(px, nx - px - bw + 1), np.arange(py, ny - py - bh + 1)
        if len(xs) == 0 or len(ys) == 0:                        # larger than the axes
            return None
        X, Y = np.meshgrid(xs, ys)
        cost = S[Y + bh, X + bw] - S[Y, X + bw] - S[Y + bh, X] + S[Y, X]
        #  matplotlib's own order for loc="best": where it would put the legend, keep it there
        #  whenever that hides no more than the cheapest position does
        l, c, r = 0, (len(xs) - 1) // 2, len(xs) - 1
        b, m, t = 0, (len(ys) - 1) // 2, len(ys) - 1
        for j, i in ((t, r), (t, l), (b, l), (b, r), (m, r), (m, l), (b, c), (t, c), (m, c)):
            if cost[j, i] <= cost.min() + 1e-9:
                return float(cost[j, i]), X[j, i], Y[j, i], bw, bh
        dist = np.full(X.shape, np.inf)
        for cx in (xs[0], 0.5 * (xs[0] + xs[-1]), xs[-1]):
            for cy in (ys[0], 0.5 * (ys[0] + ys[-1]), ys[-1]):
                dist = np.minimum(dist, np.hypot((X - cx) * sx, (Y - cy) * sy))
        j, i = np.unravel_index(np.argmin(cost + _PULL * dist), cost.shape)
        return float(cost[j, i]), X[j, i], Y[j, i], bw, bh

    options = {n: b for n, lb in sizes.items() if (b := best(lb)) is not None}
    if not options:
        ax.legend()
        return dict(ncols=1, covers={})
    ncols = 1 if 1 in options else 2
    if 2 in options and 1 in options and options[2][0] < options[1][0] - _TWO_COLUMNS:
        ncols = 2
    _, x0, y0, bw, bh = options[ncols]
    anchor = ax.transAxes.inverted().transform((ab.x0 + x0 * sx, ab.y0 + y0 * sy))
    ax.legend(loc="lower left", bbox_to_anchor=tuple(anchor), borderaxespad=0.0, ncols=ncols)
    return dict(ncols=ncols, covers={r: round(float(g[y0:y0 + bh, x0:x0 + bw].sum()), 1)
                                     for r, g in grids.items() if r != "band"})


def deterministic_figure(curves: dict, path_stem: Path, names=NAME,
                         floor: float = RESOLUTION) -> tuple[list[Path], dict]:
    """Panel (a): the exact-oracle trajectories at ``h = 1/L``."""
    with paper_style():
        fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)
        for method in PAIR:
            if method in curves:
                k, gap = curves[method]
                ax.loglog(k[1:], _off_axis(gap[1:], floor), color=METHOD_COLOR[method],
                          linestyle=METHOD_STYLE[method], label=names[method], gid="trajectory")
        ax.set_xlabel("Iteration $k$")
        ax.set_ylabel(r"Optimality gap")
        ax.set_ylim(bottom=floor)
        ax.grid(True, which="both", alpha=0.25)
        hidden = place_legend(ax)
        return _save(fig, path_stem), hidden


def stochastic_figure(curves: dict, series: dict, path_stem: Path, xlim, ylim,
                      names=NAME) -> tuple[list[Path], dict]:
    """Panels (b), (c): one batch size.  ``series[(regime, method)] = (K, mean, se)``."""
    bottom = ylim[0]
    with paper_style():
        fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)
        for method in PAIR:
            if method in curves:
                k, gap = curves[method]
                ax.loglog(k[1:], _off_axis(gap[1:], bottom * 1e-3), color="gray",
                          linestyle=METHOD_STYLE[method], label=f"{names[method]}, exact",
                          gid="exact")
            for regime in REGIMES:
                s = series.get((regime, method))
                if s is None:
                    continue
                K, mean, se = s
                ok = np.isfinite(mean)
                K, mean, se = K[ok], np.maximum(mean[ok], bottom * 1e-3), se[ok]
                line, = ax.loglog(
                    K, mean,
                    color=METHOD_COLOR[method],
                    linestyle=REGIME_STYLE[regime],
                    marker="o" if regime == "tuned" else None,
                    markersize=3,
                    label=f"{names[method]}, {REGIME_LABEL[regime]}",
                    gid=regime,
                )
                ax.fill_between(
                    K,
                    np.maximum(mean - Z95 * se, bottom * 1e-3),
                    mean + Z95 * se,
                    color=line.get_color(),
                    alpha=0.12 if regime == "tuned" else 0.06,
                    linewidth=0,
                    gid="band",
                )
        ax.set_xlabel("Iteration $k$")
        ax.set_ylabel("Last-iterate optimality gap")
        ax.set_ylim(ylim)
        ax.set_xlim(xlim)
        ax.grid(True, which="both", alpha=0.25)
        unseen = _drop_unseen_from_legend(ax)
        hidden = place_legend(ax)
        if unseen:
            hidden["not_visible"] = unseen
        return _save(fig, path_stem), hidden


def _drop_unseen_from_legend(ax) -> list[str]:
    """Curves with no point inside the axes keep their place in the plot but not in the legend
    (an entry for a curve nobody can see would only mislead)."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    unseen = []
    for line in ax.get_lines():
        x, y = (np.asarray(v, dtype=float) for v in line.get_data())
        if not np.any((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)):
            unseen.append(line.get_label())
            line.set_label("_" + line.get_label())
    return unseen


def visible_until(curves: dict, horizons, floor: float = RESOLUTION) -> int:
    """The first horizon after which no trajectory is above ``floor`` (else the last one)."""
    last = max((int(k[gap > floor].max()) for k, gap in curves.values() if np.any(gap > floor)),
               default=0)
    return next((K for K in horizons if K >= last), horizons[-1])


# --------------------------------------------------------------------------- driver

def make(run_dir, out=None, companion=None, name: str | None = None) -> dict:
    """Draw the panels of one run into ``out`` (default ``RUN/paper_figures``).

    ``companion`` is a run of the same problem, oracle, seeds and number of held-out seeds that
    supplies BW-FISTA or FB-GVI when ``run_dir`` lacks one (e.g. a ``--alpha-mom`` run of
    BW-FISTA alone).  Returns what was drawn, and records it in ``out/paper_figures.json``.
    """
    run = Run(run_dir)
    out = Path(out) if out is not None else run.path / "paper_figures"
    out.mkdir(parents=True, exist_ok=True)
    sources = {m: run for m in run.methods}
    missing = [m for m in PAIR if m not in sources]
    if missing and companion is not None:
        comp = Run(companion)
        _check_companion(run, comp)
        sources.update({m: comp for m in missing if m in comp.methods})
    names = dict(NAME)
    for method, src in sources.items():
        a = src.alpha_mom(method)
        if a is not None:
            names[method] = rf"{NAME[method]} ($\alpha'={a:.2g}$)"

    problem = problem_of(run)
    #  a companion's horizons widen the axis (an --alpha-mom run may start later)
    horizons = sorted(set().union(*(src.horizons for src in sources.values())))
    curves = {m: exact_curve(problem, m, horizons[-1], horizons, alpha_mom=src.alpha_mom(m))
              for m, src in sources.items()}
    base = name or stem(run.cfg)
    entry = dict(run=str(run.path), sources={m: str(s.path) for m, s in sources.items()},
                 labels=names)
    if run.det:
        entry["checks"] = {m: check_curve(src, m, curves[m]) for m, src in sources.items()}
        k_end = visible_until(curves, horizons)
        shown = {m: (k[k <= k_end], g[k <= k_end]) for m, (k, g) in curves.items()}
        bottom = deterministic_bottom(shown)
        files, hidden = deterministic_figure(shown, out / f"{base}_last_only", names, floor=bottom)
        entry.update(k_end=k_end, ylim_bottom=bottom, legend_covers={"det": hidden})
    else:
        xlim = (horizons[0], horizons[-1])
        panels = {}
        for m in run.cfg["batches"]:
            panels[int(m)] = {(regime, method): s for method, src in sources.items()
                              for regime in REGIMES
                              if (s := src.series(regime, method, int(m))) is not None}
        ylim = stochastic_limits(curves, panels, xlim)
        for extra in range(MAX_EXTRA_DECADES + 1):
            files, covers = [], {}
            for m, series in panels.items():
                f, covers[f"m{m}"] = stochastic_figure(curves, series,
                                                       out / f"{base}_last_m{m}", xlim, ylim,
                                                       names)
                files += f
            if extra == MAX_EXTRA_DECADES or not any(
                    c["covers"].get("tuned", 0) + c["covers"].get("theory", 0) > 0
                    for c in covers.values()):
                break
            ylim = (10.0 ** (round(math.log10(ylim[0])) - 1), ylim[1])   # room for the legend
        entry.update(xlim=list(xlim), ylim=list(ylim), legend_covers=covers,
                     extra_decades_for_legend=extra)
    entry["files"] = [f.name for f in files]

    manifest = out / "paper_figures.json"
    try:
        book = json.loads(manifest.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        book = {}
    book[base] = entry
    manifest.write_text(json.dumps(book, indent=2))
    return dict(entry, out=str(out))
