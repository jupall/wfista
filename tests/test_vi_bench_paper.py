r"""The paper's panels redrawn from finished runs.

The record set and the style of the panels, the exact-oracle trajectories (closed form against
the float64 solver, and against the run's own ``h = 1/L`` values), the axis limits, the legend
placement, the companion rules, and ``run.sh paper`` end to end.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vi_bench import algorithms as ALG
from vi_bench import exact_quadratic as EQ
from vi_bench import paper_figures as PF
from vi_bench import problems as PR

CODE = Path(__file__).resolve().parents[1]
RUN = ["bash", str(CODE / "vi_bench" / "run.sh")]


def sh(*args, check=True):
    p = subprocess.run(RUN + [str(a) for a in args], cwd=CODE, capture_output=True, text=True,
                       timeout=900)
    if check and p.returncode != 0:
        raise AssertionError(f"exit {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Smoke runs of the quadratic problem: exact oracle, stochastic oracle, and BW-FISTA
    alone with a momentum modulus below alpha (the shape of the ``--alpha-mom`` diagnostic)."""
    base = tmp_path_factory.mktemp("paper")
    out = {"det": base / "det", "stoch": base / "stoch", "solo": base / "solo"}
    common = ("--problem", "quadratic", "--preset", "smoke", "--no-figures")
    sh("run", *common, "--oracle", "det", "--out", out["det"])
    sh("run", *common, "--oracle", "stoch", "--out", out["stoch"])
    sh("run", *common, "--oracle", "stoch", "--methods", "bw-fista", "--alpha-mom", "0.5",
       "--out", out["solo"])
    return out


# --------------------------------------------------------------------------- pieces

def test_record_set():
    #  iteration 0 and 300 log-spaced iterations up to the largest horizon, here 1e5
    expected = np.unique(np.concatenate([
        np.array([0], dtype=np.int64),
        np.round(np.geomspace(1, 100000, 300)).astype(np.int64)]))
    assert np.array_equal(PF.records(100000), expected)
    ks = PF.records(5000, [10, 20, 50, 100, 5000])
    assert ks[0] == 0 and ks[-1] == 5000 and np.all(np.diff(ks) > 0)
    assert {10, 20, 50, 100}.issubset(set(ks.tolist()))


@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi"])
def test_exact_curve_is_the_float64_run(method):
    """On the quadratic the closed form and the float64 solver give the same trajectory wherever
    float64 resolves the gap."""
    P = PR.QuadraticProblem()
    k, gap = PF.exact_curve(P, method, 150, [40, 150])
    res = ALG.run(P, method, 1.0 / P.L, 150, oracle="det", track_k=k)
    sim = res.track_gap[:, 0]
    keep = gap > 1e-12
    assert keep.sum() > 20
    np.testing.assert_allclose(sim[keep], gap[keep], rtol=1e-6)


def test_exact_curve_passes_the_momentum_modulus():
    P = PR.QuadraticProblem()
    k, q0 = PF.exact_curve(P, "bw-fista", 60, alpha_mom=0.0)
    ref = EQ.expected(P, "bw-fista-q0", 1.0 / P.L, 60, None, ks=k)["gap"][:, 0]
    np.testing.assert_array_equal(q0, ref)
    _, full = PF.exact_curve(P, "bw-fista", 60)
    assert full[-1] < 1e-3 * q0[-1]            # q = alpha h accelerates: the modulus is used


def test_trajectory_check_allows_momentum_rounding_only():
    """The check tolerates the K^2 eps rounding of a long momentum run (2.8 K^2 eps measured
    at K = 1e5 on the logistic problem at kappa_loc = 1e4), not a difference at short K."""
    class Stub:                                        # all check_curve reads from a run
        def __init__(self, pairs):
            self.pairs = pairs

        def unit_step_values(self, method):
            return self.pairs

    K = np.array([10, 100_000])
    v = np.array([2.6, 1e-14])
    run = Stub(list(zip(K.tolist(), v.tolist())))
    late = PF.check_curve(run, "bw-fista", (K, v * (1 + np.array([0.0, 2.8e10 * PF.EPS]))))
    assert late["ok"] and late["k_at_max"] == 100_000
    assert late["tolerance_at_max"] == PF.check_tolerance(100_000) > 2.8e10 * PF.EPS
    early = PF.check_curve(run, "bw-fista", (K, v * (1 + np.array([1e-4, 0.0]))))
    assert not early["ok"] and early["k_at_max"] == 10
    assert PF.check_tolerance(10) < 1.1 * PF.CHECK_RTOL


def test_deterministic_bottom_follows_the_data_above_the_float_floor():
    k = np.arange(0, 4)
    floor = PF.RESOLUTION
    assert PF.deterministic_bottom({"a": (k, np.array([9.0, 1.0, 4.3e-16, 1e-15]))}) == 1e-16
    #  a curve that reaches the floor, or goes negative there, keeps the float64 resolution
    assert PF.deterministic_bottom({"a": (k, np.array([9.0, 1.0, 4.3e-16, 1e-15])),
                                    "b": (k, np.array([9.0, 1e-3, 1e-25, 1e-26]))}) == floor
    assert PF.deterministic_bottom({"a": (k, np.array([9.0, 1e-12, -2e-28, 3e-29]))}) == floor
    #  the value at k = 0 is not drawn
    assert PF.deterministic_bottom({"a": (k, np.array([1e-30, 1.0, 0.5, 0.2]))}) == 0.1


def test_visible_until_and_stem():
    k = np.arange(0, 101)
    curves = {"bw-fista": (k, 10.0 ** (-k / 2.0)), "fb-gvi": (k, 10.0 ** (-k / 4.0))}
    #  fb-gvi is above 1e-20 until k = 79; the first horizon at or after it is 80
    assert PF.visible_until(curves, [10, 50, 80, 100]) == 80
    assert PF.visible_until(curves, [10, 50]) == 50
    cfg = dict(problem="logistic", oracle="stoch", constants="sharp", alpha_mom=0.1,
               tune_stat="median")
    assert PF.stem(cfg) == "logistic_stochastic_sharp_alphamom_median"
    assert PF.stem(dict(problem="quadratic", oracle="det")) == "quadratic_deterministic"


def test_paper_style_survives_the_report_style():
    from vi_bench import plots  # noqa: F401  (switches the global style to serif)
    assert matplotlib.rcParams["font.family"] == ["serif"]
    with PF.paper_style():
        assert matplotlib.rcParams["font.family"] == ["sans-serif"]
        assert matplotlib.rcParams["axes.prop_cycle"] == matplotlib.rcParamsDefault[
            "axes.prop_cycle"]
        for key, value in PF.RC.items():
            assert matplotlib.rcParams[key] == value
    assert matplotlib.rcParams["font.family"] == ["serif"]


def test_legend_goes_where_no_curve_is():
    with PF.paper_style():
        fig, ax = plt.subplots(figsize=PF.FIGSIZE, constrained_layout=True)
        x = np.linspace(0.0, 1.0, 50)
        for i, gid in enumerate(["tuned", "theory", "exact"] * 2):
            ax.plot(x, 0.62 + 0.07 * i + 0.02 * x, gid=gid, label=f"curve {i}")
        ax.set_ylim(0.0, 1.05)
        info = PF.place_legend(ax)
        fig.canvas.draw()
        box = ax.get_legend().get_window_extent()
        axes = ax.get_window_extent()
        plt.close(fig)
    assert info["ncols"] == 1
    assert all(v == 0.0 for v in info["covers"].values())
    assert box.y1 < axes.y0 + 0.62 * axes.height       # below every curve


def test_y_limits_bracket_every_band():
    K = np.array([10, 100, 1000])
    panels = {1: {("tuned", "bw-fista"): (K, np.array([1.0, 0.1, 0.004]),
                                          np.array([0.1, 0.01, 0.001]))},
              10: {("theory", "fb-gvi"): (K, np.array([12.0, 5.0, 2.0]), np.zeros(3))}}
    curves = {"bw-fista": (np.arange(0, 1001), np.full(1001, 3.0))}
    lo, hi = PF.stochastic_limits(curves, panels, (10, 1000))
    assert lo == 1e-3                                  # decade below 0.004 - 1.96 * 0.001
    assert hi == 20.0                                  # 1.5 * 12 = 18 -> 20


# --------------------------------------------------------------------------- end to end

def test_paper_command_draws_every_panel(runs, tmp_path):
    out = tmp_path / "figs"
    p = sh("paper", runs["det"], runs["stoch"], "--out", out)
    names = {f.name for f in out.iterdir()}
    for stem in ("quadratic_deterministic_last_only", "quadratic_stochastic_last_m1",
                 "quadratic_stochastic_last_m10"):
        assert {stem + ".pdf", stem + ".png"} <= names
    book = json.loads((out / "paper_figures.json").read_text())
    det = book["quadratic_deterministic"]
    assert all(c["ok"] and c["n"] >= 2 for c in det["checks"].values())
    assert "MISMATCH" not in p.stdout and p.stdout.count(": ok") == 2

    #  the stochastic panels plot the held-out mean +- 1.96 se, inside the shared limits
    run = PF.Run(runs["stoch"])
    lo, hi = book["quadratic_stochastic"]["ylim"]
    for m in (1, 10):
        for method in PF.PAIR:
            for regime in PF.REGIMES:
                K, mean, se = run.series(regime, method, m)
                assert np.all(mean - PF.Z95 * se >= lo) or np.all(mean >= lo)
                assert np.all(mean + PF.Z95 * se <= hi)


def test_default_output_is_inside_the_run(runs):
    sh("paper", runs["det"])
    assert (runs["det"] / "paper_figures" / "quadratic_deterministic_last_only.pdf").exists()


def test_companion_supplies_the_missing_method(runs, tmp_path):
    out = tmp_path / "solo"
    sh("paper", runs["solo"], "--companion", runs["stoch"], "--out", out)
    entry = json.loads((out / "paper_figures.json").read_text())[
        "quadratic_stochastic_alphamom"]
    assert entry["sources"]["bw-fista"] == str(runs["solo"])
    assert entry["sources"]["fb-gvi"] == str(runs["stoch"])
    assert "alpha'=0.5" in entry["labels"]["bw-fista"]
    #  a companion with another oracle is refused
    p = sh("paper", runs["solo"], "--companion", runs["det"], "--out", out, check=False)
    assert p.returncode != 0 and "differs" in p.stderr and "oracle" in p.stderr


def test_shared_output_keeps_runs_apart(runs, tmp_path):
    out = tmp_path / "both"
    sh("paper", runs["stoch"], runs["stoch"], "--out", out)
    names = {f.name for f in out.iterdir()}
    assert f"{runs['stoch'].name}_last_m1.pdf" in names        # same stem twice: run names
