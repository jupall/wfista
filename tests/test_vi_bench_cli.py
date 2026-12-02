r"""The bash entry point, the CLI, the report and the figures.

End-to-end runs of the ``smoke`` preset through ``vi_bench/run.sh`` on both problems and both
oracles; the files a run writes, their mutual consistency, caching, the CLI-to-config mapping,
``report`` rebuilds and ``info``.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1]
RUN = ["bash", str(CODE / "vi_bench" / "run.sh")]


def sh(*args, check=True):
    p = subprocess.run(RUN + [str(a) for a in args], cwd=CODE, capture_output=True, text=True,
                       timeout=900)
    if check and p.returncode != 0:
        raise AssertionError(f"exit {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def quad_stoch(tmp_path_factory):
    out = tmp_path_factory.mktemp("q_stoch")
    p = sh("run", "--problem", "quadratic", "--oracle", "stoch", "--preset", "smoke",
           "--out", out)
    return out, p


@pytest.fixture(scope="module")
def logi_det(tmp_path_factory):
    out = tmp_path_factory.mktemp("l_det")
    p = sh("run", "--problem", "logistic", "--oracle", "det", "--preset", "smoke", "--out", out,
           "--no-figures")
    return out, p


def test_help_and_unknown_command():
    assert "vi_bench/run.sh run" in sh("help").stdout
    p = sh("frobnicate", check=False)
    assert p.returncode == 2 and "unknown command" in p.stderr


def test_run_writes_every_file(quad_stoch):
    out, p = quad_stoch
    for f in ("config.json", "problem.json", "results.json", "report.md", "tuning.csv",
              "selection.csv", "eval.csv", "summary.csv", "checks.csv"):
        assert (out / f).exists(), f
    figs = {f.stem for f in (out / "figures").glob("*.png")}
    for m in (1, 10):
        for stem in ("gap_tuned", "w2sq_tuned", "gap_theory", "steps", "bound_ratio"):
            assert f"{stem}_m{m}" in figs
    assert "gap_vs_calls_tuned" in figs
    assert len(list((out / "figures").glob("*.pdf"))) == len(figs)


def test_row_counts_match_the_protocol(quad_stoch):
    out, _ = quad_stoch
    cfg = json.loads((out / "config.json").read_text())["config"]
    J, H, B, M = len(cfg["gammas"]), len(cfg["horizons"]), len(cfg["batches"]), len(cfg["methods"])
    assert len(rows(out / "tuning.csv")) == M * B * H * J * cfg["n_tune"]
    assert len(rows(out / "selection.csv")) == M * B * H
    assert len(rows(out / "eval.csv")) == M * B * H * 2 * cfg["n_eval"]
    assert len(rows(out / "summary.csv")) == M * B * H * 2
    #  every run of horizon K has exactly K iterations and m K oracle calls
    for r in rows(out / "eval.csv"):
        assert int(r["iters"]) == int(r["K"])
        assert int(r["oracle_calls"]) == int(r["m"]) * int(r["K"])


def test_csv_equals_json(quad_stoch):
    out, _ = quad_stoch
    res = json.loads((out / "results.json").read_text())
    for name in ("summary", "checks", "eval"):
        a = rows(out / f"{name}.csv")
        assert len(a) == len(res[name])
        for x, y in zip(a, res[name]):
            for k in ("gap", "gap_mean", "bound", "measured"):
                if k in y:
                    assert float(x[k]) == pytest.approx(float(y[k]), rel=1e-12, abs=0)


def test_quadratic_theory_checks_pass_exactly(quad_stoch):
    out, _ = quad_stoch
    ch = rows(out / "checks.csv")
    assert ch and all(c["status"] == "pass" for c in ch)
    assert all(c["measured_kind"] == "exact expectation" for c in ch)
    md = (out / "report.md").read_text()
    assert (f"{len(ch)} checks: **{len(ch)} pass, 0 inconclusive, 0 unresolved, "
            "0 violations.**") in md


def test_report_sections_and_rebuild(quad_stoch):
    out, _ = quad_stoch
    md = (out / "report.md").read_text()
    for sec in ("## 1. Setting", "## 2. Methods", "## 3. Protocol", "## 4. Results",
                "### 4.1 Tuned step", "### 4.2 Theory step", "### 4.4 Rates",
                "### 4.5 Step selection", "## 5. Theory checks", "## 6. Simulation sanity",
                "## 7. Findings", "## 8. Figures", "Chambolle–Pock", "fresh run"):
        assert sec in md, sec
    sh("report", out, "--no-figures")
    md2 = (out / "report.md").read_text()
    stamp = lambda t: re.sub(r"Report built [0-9: -]+\.", "", t)
    assert "## 8. Figures" not in md2
    #  same numbers => same report (bar the build time and the figure section)
    assert stamp(md).split("## 8. Figures")[0].strip() == stamp(md2).strip()


def test_second_run_is_cached(quad_stoch):
    out, _ = quad_stoch
    p = sh("run", "--problem", "quadratic", "--oracle", "stoch", "--preset", "smoke", "--out",
           out, "--no-figures")
    assert "8 task(s) cached, 0 to run" in p.stdout


def test_logistic_det(logi_det):
    out, _ = logi_det
    prob = json.loads((out / "problem.json").read_text())
    assert prob["facts"]["alpha"] == 0 and not prob["facts"]["separability"]["separable"]
    ch = rows(out / "checks.csv")
    assert ch and all(c["status"] == "pass" for c in ch)
    srcs = {c["source"] for c in ch}
    assert {"Thm A", "Diao Thm 5.2"} <= srcs
    th = [r for r in rows(out / "summary.csv") if r["regime"] == "theory"]
    assert all(float(r["gamma"]) == pytest.approx(1.0) for r in th)      # h = 1/L
    assert not (out / "figures").exists()


def test_cli_flags_reach_the_config(tmp_path):
    sh("run", "--problem", "quadratic", "--kappa", "10", "--d", "4", "--oracle", "stoch",
       "--batch", "3", "--horizons", "4", "9", "--n-tune", "2", "--n-eval", "2", "--gammas",
       "0.1", "1", "--tune-stat", "median", "--constants", "sharp",
       "--methods", "bw-fista", "fb-gvi", "bw-fista-q0", "--seed", "7", "--out", tmp_path,
       "--no-figures")
    cfg = json.loads((tmp_path / "config.json").read_text())["config"]
    assert cfg["batches"] == [3] and cfg["horizons"] == [4, 9] and cfg["gammas"] == [0.1, 1.0]
    assert cfg["n_tune"] == 2 and cfg["n_eval"] == 2 and cfg["tune_stat"] == "median"
    assert cfg["theory"] == "conference" and cfg["constants"] == "sharp" and cfg["master_seed"] == 7
    assert cfg["methods"] == ["bw-fista", "fb-gvi", "bw-fista-q0"]
    facts = json.loads((tmp_path / "problem.json").read_text())["facts"]
    assert facts["d"] == 4 and facts["kappa"] == pytest.approx(10.0)
    assert {r["method"] for r in rows(tmp_path / "summary.csv")} == {"bw-fista", "fb-gvi",
                                                                     "bw-fista-q0"}
    assert all(c["status"] == "pass" for c in rows(tmp_path / "checks.csv"))


def test_quadratic_defaults_are_the_papers():
    """``--problem quadratic`` alone is the paper's setting: kappa = 1e4, L = 1, c = 0.3 * 1,
    mu_0 = N(0, I); the ``full`` preset runs the paper's horizons."""
    from vi_bench.__main__ import PAPER_HORIZONS, PRESETS, build_parser, make_problem

    P, kw = make_problem(build_parser().parse_args(["run", "--problem", "quadratic"]))
    assert kw == dict(init_scale=1.0, kappa=1e4, center=0.3, basis_seed=0,
                      normalization="fixed_L")
    assert P.L == pytest.approx(1.0) and P.alpha == pytest.approx(1e-4)
    _, kw = make_problem(build_parser().parse_args(
        ["run", "--problem", "quadratic", "--normalization", "unit_alpha", "--kappa", "30"]))
    assert kw["center"] == 0.5 and kw["normalization"] == "unit_alpha"
    assert PRESETS["full"]["horizons"] == PAPER_HORIZONS
    assert PAPER_HORIZONS[0] == 10 and PAPER_HORIZONS[-1] == 100000 and len(PAPER_HORIZONS) == 15


def test_report_without_results_fails(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    p = sh("report", tmp_path, check=False)
    assert p.returncode != 0 and "did not finish" in p.stderr


def test_info():
    p = sh("info", "--problem", "logistic", "--batch", "1", "--horizons", "10")
    assert "Thm B (conference) argmin" in p.stdout and "Diao Thm 5.7" in p.stdout
    assert '"separable": false' in p.stdout


def test_logistic_feature_scale_and_split(tmp_path):
    """``--feature-scale`` reaches the problem (by default 0.0281: the experiment's
    ``kappa_loc = 1e4``); ``--split`` gives the unsplit run's cache."""
    from vi_bench.__main__ import build_parser, make_problem

    P, kw = make_problem(build_parser().parse_args(["run", "--problem", "logistic"]))
    assert kw["feature_scale"] == 0.0281 and P.L == pytest.approx(0.25, rel=1e-14)
    assert P.facts()["kappa_loc"] == pytest.approx(1e4, rel=2e-3)
    args = ["run", "--problem", "logistic", "--oracle", "stoch", "--preset", "smoke",
            "--feature-scale", "0.3", "--no-figures"]
    sh(*args, "--out", tmp_path / "whole")
    p = sh(*args, "--jobs", "2", "--split", "--out", tmp_path / "split")
    assert "split into blocks" in p.stdout and (tmp_path / "split" / "blocks").is_dir()
    meta = json.loads((tmp_path / "split" / "config.json").read_text())
    assert meta["config"]["problem_kw"]["feature_scale"] == 0.3
    facts = json.loads((tmp_path / "split" / "problem.json").read_text())["facts"]
    assert facts["kappa_loc"] == pytest.approx(131.7, rel=1e-3)
    ign = lambda k: k in ("seconds", "split") or k.startswith("quad_")
    load = lambda d: {f.name: {k: v for k, v in json.loads(f.read_text())["result"].items()
                               if k != "selection"}
                      | {"selection": [{k: v for k, v in r.items() if not ign(k)} for r in
                                       json.loads(f.read_text())["result"]["selection"]]}
                      for f in sorted((d / "cache").glob("*.json"))}
    assert load(tmp_path / "split") == load(tmp_path / "whole")
    assert all(c["status"] == "pass" for c in rows(tmp_path / "split" / "checks.csv"))


def test_logistic_feature_scale_reaches_the_outputs(tmp_path):
    """The feature scale reaches ``config.json``, ``problem.json``, the report and ``info``."""
    out = tmp_path / "s03"
    sh("run", "--problem", "logistic", "--oracle", "det", "--preset", "smoke",
       "--feature-scale", "0.3", "--no-figures", "--out", out)
    meta = json.loads((out / "config.json").read_text())
    assert meta["config"]["problem_kw"]["feature_scale"] == 0.3
    facts = json.loads((out / "problem.json").read_text())["facts"]
    assert facts["feature_scale"] == 0.3 and facts["L"] == pytest.approx(0.25, rel=1e-14)
    assert "drawn with standard deviation 0.3" in (out / "report.md").read_text()
    assert all(c["status"] == "pass" for c in rows(out / "checks.csv"))
    p = sh("info", "--problem", "logistic", "--feature-scale", "0.3", "--batch", "1",
           "--horizons", "10")
    assert '"feature_scale": 0.3' in p.stdout
