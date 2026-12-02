r"""Figures of a finished run's report (matplotlib, single-panel PDFs + PNGs).

Encoding: hue and line style = method (BW-FISTA blue solid, FB-GVI orange dashed, the ``q = 0``
ablation green dash-dot, always with a legend); lightness = batch size ``m`` (an ordinal ramp
inside each hue); grey dotted = theory.  Markers are means over the held-out seeds and whiskers
the interquartile range.  Every plotted number is also in ``summary.csv`` / ``checks.csv``.
Importing this module sets matplotlib's global style (``paper_figures`` resets it).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .protocol import RESOLUTION

INK, GREY, GRID, FRAME = "#111111", "#7d7d7d", "#dedede", "#555555"
HUE = {"bw-fista": "#1f6ab5", "fb-gvi": "#c9541a", "bw-fista-q0": "#1baf7a"}
RAMP = {"bw-fista": ["#8fb8e0", "#4e8fcd", "#1f6ab5", "#0d3b6f"],
        "fb-gvi": ["#f4a274", "#e8763a", "#c9541a", "#7d2f08"],
        "bw-fista-q0": ["#9fdcc2", "#52c497", "#1baf7a", "#0b6a47"]}
LS = {"bw-fista": "-", "fb-gvi": "--", "bw-fista-q0": "-."}
MK = {"bw-fista": "o", "fb-gvi": "s", "bw-fista-q0": "^"}
LABEL = {"bw-fista": "BW-FISTA", "fb-gvi": "FB-GVI", "bw-fista-q0": "BW-FISTA (q = 0)"}
METRIC = {"gap": "gap", "w2sq": r"$W_2^2$", "lift_dist2": r"$\|T_K-T^\star\|^2$",
          "min_gap": "best-iterate gap"}
SIZE = (5.44, 3.40)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.2, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.edgecolor": FRAME, "axes.linewidth": 0.6,
    "lines.linewidth": 1.2, "lines.markersize": 3.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

GAP = r"$\mathcal{F}(\mu_K)-\mathcal{F}(\mu^\star)$"
W2 = r"$W_2^2(\mu_K,\mu^\star)$"
KLAB = r"horizon $K$ (a fresh run of $K$ iterations per point)"


def _ramp(method, m, batches):
    if len(batches) <= 1:
        return HUE[method]
    r = RAMP[method]
    i = list(batches).index(m)
    return r[int(round(i * (len(r) - 1) / (len(batches) - 1)))]


def _fig(xlabel, ylabel):
    fig, ax = plt.subplots(figsize=SIZE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


def _title(ax, text):
    ax.set_title(text, fontsize=8.5, color=INK, loc="left")


def _save(fig, out: Path, name: str, made: list):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
    made.append(name)


def _pos(y):
    y = np.asarray(y, dtype=float)
    return np.where((y > 0) & np.isfinite(y), y, np.nan)


def _errbar(ax, x, mean, lo, hi, **kw):
    mean, lo, hi = _pos(mean), _pos(lo), _pos(hi)
    yerr = np.vstack([np.clip(mean - lo, 0, None), np.clip(hi - mean, 0, None)])
    yerr = np.where(np.isfinite(yerr), yerr, 0.0)
    ax.errorbar(x, mean, yerr=yerr, capsize=0, elinewidth=0.6, **kw)


def _main(rs, key):
    r"""The plotted centre: the exact expectation where it exists (quadratic: what the checks
    use, free of Monte Carlo error and of the float64 floor), otherwise the held-out mean."""
    ex = {"gap": "exact_gap", "w2sq": "exact_w2sq"}[key]
    if rs and all(ex in r for r in rs):
        return [r[ex] for r in rs], True
    return [r[f"{key}_mean"] for r in rs], False


def _floor_band(ax, exact):
    r"""Shade the values a float64 run cannot resolve (simulated values only)."""
    lo, hi = ax.get_ylim()
    if exact or lo >= RESOLUTION:
        return
    ax.axhspan(lo, RESOLUTION, fc="#f1f1f1", ec="none", zorder=0,
               label=_note(ax, "below the float64 resolution (rounding noise)"))
    ax.set_ylim(lo, hi)


def _rows(summary, regime, method, m):
    rs = [r for r in summary if r["regime"] == regime and r["method"] == method and r["m"] == m]
    return sorted(rs, key=lambda r: r["K"])


def _checks(checks, regime, method, m, metric):
    cs = [c for c in checks if c["regime"] == regime and c["method"] == method and c["m"] == m
          and c["metric"] == metric]
    return sorted(cs, key=lambda c: c["K"])


def _legend(ax):
    #  always present: a single line still has to say which method it is; insertion order
    #  (matplotlib would list error-bar containers after plain lines)
    hs, ls = ax.get_legend_handles_labels()
    order = getattr(ax, "_vb_order", [])
    pairs = sorted(zip(hs, ls), key=lambda hl: order.index(hl[1]) if hl[1] in order else 1e9)
    hs, ls = [h for h, _ in pairs], [l for _, l in pairs]
    if len(hs) > 4:      # crowded: a two-column legend under the axes, never over the data
        ax.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
                  columnspacing=1.2, handlelength=2.6)
    else:
        ax.legend(hs, ls, loc="best")


def _note(ax, label):
    if not hasattr(ax, "_vb_order"):
        ax._vb_order = []
    ax._vb_order.append(label)
    return label


def _xfit(ax, xs, integer_ticks=True):
    r"""Pin the x-range to the data (``errorbar`` widens log axes) and label the ticks plainly."""
    xs = np.asarray([x for x in xs if np.isfinite(x) and x > 0], dtype=float)
    if not len(xs):
        return
    lo, hi = xs.min(), xs.max()
    ax.set_xlim(lo / 1.3, hi * 1.3)
    if integer_ticks:
        u = np.unique(xs)
        if len(u) <= 12:
            from matplotlib.ticker import FixedLocator, NullLocator
            ax.xaxis.set_major_locator(FixedLocator(u))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([f"{int(v):d}" if float(v).is_integer() else f"{v:g}" for v in u])


def make_all(res: dict, cfg: dict, facts: dict, out: Path) -> list[str]:
    summary, checks = res["summary"], res["checks"]
    methods = list(cfg["methods"])
    stoch = cfg["oracle"] == "stoch"
    batches = [int(b) for b in cfg["batches"]] if stoch else [0]
    horizons = [int(k) for k in cfg["horizons"]]
    made: list[str] = []
    head = f"{facts['name']}, {'Monte Carlo oracle' if stoch else 'exact oracle'}"

    for m in batches:
        sfx = f"m{m}" if stoch else "det"
        mlab = f", batch m = {m}" if stoch else ""

        # ---- tuned step: last-iterate gap and W2^2 against K
        for name, ylabel, key in (("gap", GAP, "gap"), ("w2sq", W2, "w2sq")):
            fig, ax = _fig(KLAB, ylabel + " (last iterate)")
            n = 0
            exact_all = True
            for meth in methods:
                rs = _rows(summary, "tuned", meth, m)
                if rs:
                    y, exact = _main(rs, key)
                    exact_all &= exact
                    lo = [r[f"{key}_q25"] for r in rs] if stoch else y
                    hi = [r[f"{key}_q75"] for r in rs] if stoch else y
                    _errbar(ax, [r["K"] for r in rs], y, lo, hi,
                            color=HUE[meth], ls=LS[meth], marker=MK[meth],
                            label=_note(ax, f"{LABEL[meth]}, tuned step"
                                            + (" (exact E)" if exact else "")))
                    n += 1
                ss = sorted([x for x in res["selection"] if x["method"] == meth
                             and x["m"] == m and "exact_best" in x], key=lambda x: x["K"])
                if key == "gap" and ss:
                    ax.plot([x["K"] for x in ss], _pos([x["exact_best"] for x in ss]),
                            color=HUE[meth], ls=":", lw=0.9, marker=MK[meth], mfc="white",
                            ms=3.2, label=_note(ax, f"{LABEL[meth]}, noise-free tuning"))
                    n += 1
            if n:
                _xfit(ax, horizons)
                _floor_band(ax, exact_all)
                _title(ax, head + mlab + ": tuned step")
                _legend(ax)
                _save(fig, out, f"{name}_tuned_{sfx}", made)
            else:
                plt.close(fig)

        # ---- theory step: gap against K, with every gap guarantee at that step
        if "theory" in cfg["regimes"]:
            fig, ax = _fig(KLAB, GAP)
            n = 0
            for meth in methods:
                rs = _rows(summary, "theory", meth, m)
                if not rs:
                    continue
                K = [r["K"] for r in rs]
                y, exact = _main(rs, "gap")
                exact_all = exact if n == 0 else (exact_all and exact)
                lo = [r["gap_q25"] for r in rs] if stoch else y
                hi = [r["gap_q75"] for r in rs] if stoch else y
                _errbar(ax, K, y, lo, hi, color=HUE[meth], ls=LS[meth], marker=MK[meth],
                        label=_note(ax, f"{LABEL[meth]}, last iterate"
                                        + (" (exact E)" if exact else "")))
                n += 1
                cs = _checks(checks, "theory", meth, m, "gap")
                if cs:
                    ax.plot([c["K"] for c in cs], _pos([c["bound"] for c in cs]), color=GREY,
                            ls=":", marker=MK[meth], mfc="none", ms=3.4, lw=1.0,
                            label=_note(ax, f"guarantee for {LABEL[meth]} "
                                            f"({cs[0]['source']})"))
                    n += 1
                if not cs and not _checks(checks, "theory", meth, m, "min_gap"):
                    other = sorted({c["source"] for c in checks if c["regime"] == "theory"
                                    and c["method"] == meth and c["m"] == m})
                    if other:
                        ax.plot([], [], ls="none",
                                label=_note(ax, f"{LABEL[meth]}: guarantee on distances only ("
                                                f"{', '.join(other)}; see bound_ratio)"))
                        n += 1
                cs = _checks(checks, "theory", meth, m, "min_gap")
                if cs:
                    mins = [r.get("min_gap_mean", np.nan) for r in rs]
                    ax.plot(K, _pos(mins), color=HUE[meth], ls=":", marker=MK[meth], mfc="white",
                            label=_note(ax, f"{LABEL[meth]}, best tracked iterate"))
                    ax.plot([c["K"] for c in cs], _pos([c["bound"] for c in cs]), color=GREY,
                            ls=":", marker="D", mfc="none", ms=3.2, lw=1.0,
                            label=_note(ax, f"best-iterate guarantee for {LABEL[meth]} "
                                            "(Diao Thm 5.7)"))
                    n += 2
            if n:
                _xfit(ax, horizons)
                _floor_band(ax, exact_all)
                _title(ax, head + mlab + ": step prescribed by the theory")
                _legend(ax)
                _save(fig, out, f"gap_theory_{sfx}", made)
            else:
                plt.close(fig)

        # ---- selected and prescribed steps
        fig, ax = _fig(r"horizon $K$", r"step $hL$")
        g = np.asarray(cfg["gammas"], dtype=float)
        ax.axhspan(g.min(), g.max(), fc="#ececec", ec="#c8c8c8", lw=0.5, zorder=0,
                   label=_note(ax, "range of the tuning grid"))
        n = 1
        for meth in methods:
            for reg in cfg["regimes"]:
                rs = _rows(summary, reg, meth, m)
                if rs:
                    ax.plot([r["K"] for r in rs], [r["gamma"] for r in rs], color=HUE[meth],
                            ls=LS[meth] if reg == "tuned" else ":", marker=MK[meth],
                            mfc=HUE[meth] if reg == "tuned" else "white",
                            label=_note(ax, f"{LABEL[meth]}, {reg} step"))
                    n += 1
        _xfit(ax, horizons)
        _title(ax, head + mlab + ": selected and prescribed steps")
        _legend(ax)
        _save(fig, out, f"steps_{sfx}", made)

        # ---- measured / guaranteed at the theory step, one line per (method, metric)
        if "theory" in cfg["regimes"]:
            fig, ax = _fig(r"horizon $K$", "measured / guaranteed  (theory step)")
            n = 0
            for meth in methods:
                for metric in ("gap", "min_gap", "w2sq", "lift_dist2"):
                    cs = _checks(checks, "theory", meth, m, metric)
                    if cs:
                        ax.plot([c["K"] for c in cs], _pos([c["ratio"] for c in cs]),
                                color=HUE[meth], ls=LS[meth],
                                marker={"gap": MK[meth], "min_gap": "D", "w2sq": "v",
                                        "lift_dist2": "v"}[metric],
                                mfc=HUE[meth] if metric == "gap" else "white",
                                label=_note(ax, f"{LABEL[meth]}, {METRIC[metric]} "
                                                f"({cs[0]['source']})"))
                        n += 1
            if n:
                ax.axhline(1.0, color=GREY, ls=":", lw=1.0,
                           label=_note(ax, "measured = guaranteed"))
                _xfit(ax, horizons)
                _title(ax, head + mlab + ": below 1 = the guarantee holds")
                _legend(ax)
                _save(fig, out, f"bound_ratio_{sfx}", made)
            else:
                plt.close(fig)

    # ---- every batch size against the oracle budget m K (tuned step)
    if stoch:
        fig, ax = _fig(r"oracle calls $mK$ (samples drawn)", GAP + " (last iterate)")
        n, xs = 0, []
        for meth in methods:
            for m in batches:
                rs = _rows(summary, "tuned", meth, m)
                if rs:
                    x = [r["oracle_calls"] for r in rs]
                    xs += x
                    ax.plot(x, _pos([r["gap_mean"] for r in rs]),
                            color=_ramp(meth, m, batches), ls=LS[meth], marker=MK[meth],
                            label=_note(ax, f"{LABEL[meth]}, m = {m}"))
                    n += 1
        if n:
            _xfit(ax, xs, integer_ticks=False)
            _title(ax, head + ": tuned step, darker = larger batch")
            _legend(ax)
            _save(fig, out, "gap_vs_calls_tuned", made)
        else:
            plt.close(fig)
    return made
