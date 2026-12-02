r"""Seed streams and the fresh-run protocol.

What is pinned: every run of a horizon ``K`` performs exactly ``K`` iterations from ``mu_0``;
tuning and evaluation never share noise, nor do two horizons; all steps of one tuning seed and
both methods share their noise (common random numbers); the selection rule (mean / median,
divergence = ``+inf``, edge flags); caching; and that every theory check of a small run passes
(exactly on the quadratic, by a Monte Carlo bound on the logistic problem).
"""

from __future__ import annotations

import numpy as np
import pytest

from vi_bench import algorithms as AL
from vi_bench import problems as PR
from vi_bench import protocol as PC
from vi_bench import rng as RNG


@pytest.fixture(scope="module")
def quad():
    return PR.QuadraticProblem()


@pytest.fixture(scope="module")
def logi():
    return PR.LogisticProblem()


# ---------------------------------------------------------------- streams
def test_stream_keys_are_disjoint_and_reproducible():
    keys = [("tune", 1, 10, 0), ("eval", 1, 10, 0), ("tune", 10, 10, 0), ("tune", 1, 20, 0),
            ("tune", 1, 10, 1)]
    first = [RNG.stream(0, *k).standard_normal(4) for k in keys]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert not np.allclose(first[i], first[j])
    assert np.array_equal(RNG.stream(0, *keys[0]).standard_normal(4), first[0])
    assert not np.allclose(RNG.stream(1, *keys[0]).standard_normal(4), first[0])


# ---------------------------------------------------------------- selection
def test_stat_and_selection_rule():
    G = np.array([[1.0, 2.0, 3.0], [0.5, np.inf, 0.1], [1.0, 1.0, 1.0]])
    mean = PC._stat(G, "mean")
    med = PC._stat(G, "median")
    assert mean[1] == np.inf and int(np.argmin(mean)) == 2
    assert med[1] == 0.5 and int(np.argmin(med)) == 1
    G = np.array([[np.nan, 1.0]])
    assert PC._stat(G, "mean")[0] == np.inf


def _cfg(**kw):
    base = dict(oracle="stoch", batches=(2,), horizons=(7, 23), n_tune=3, n_eval=4,
                gammas=(0.01, 0.1, 0.5, 1.0))
    base.update(kw)
    return PC.Config(**base).validate()


@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi"])
def test_every_run_has_exactly_K_iterations(quad, method):
    cfg = _cfg()
    facts = quad.facts()
    for K in cfg.horizons:
        out = PC.run_task(quad, facts, cfg, method, 2, K)
        assert all(r["iters"] == K for r in out["tuning"] + out["eval"] if not r["diverged"])
        assert len(out["tuning"]) == len(cfg.gammas) * cfg.n_tune
        assert len(out["eval"]) == 2 * cfg.n_eval
        assert all(r["oracle_calls"] == 2 * K for r in out["eval"])


def test_tuning_and_eval_reproduce_direct_runs(quad):
    r"""The protocol's numbers are those of direct fresh runs with the documented stream keys."""
    cfg = _cfg()
    K, m = 23, 2
    out = PC.run_task(quad, quad.facts(), cfg, "bw-fista", m, K)
    gam = np.array(cfg.gammas)
    S = cfg.n_tune
    gens = RNG.streams(cfg.master_seed, "tune", m, K, S)
    res = AL.run(quad, "bw-fista", np.repeat(gam / quad.L, S), K, oracle="stoch", m=m,
                 gens=gens, seed_index=np.tile(np.arange(S), len(gam)))
    g = AL.evaluate(quad, res)["gap"]
    assert np.allclose([r["gap"] for r in out["tuning"]], g, rtol=0, atol=0)
    sel = out["selection"][0]
    stat = g.reshape(len(gam), S).mean(1)
    assert sel["j_star"] == int(np.argmin(stat))
    #  held-out: eval streams, the selected step and the theory step
    h_t = sel["h_star"]
    h_th = [r for r in out["summary"] if r["regime"] == "theory"][0]["h"]
    gens = RNG.streams(cfg.master_seed, "eval", m, K, cfg.n_eval)
    res = AL.run(quad, "bw-fista", np.repeat([h_t, h_th], cfg.n_eval), K, oracle="stoch", m=m,
                 gens=gens, seed_index=np.tile(np.arange(cfg.n_eval), 2))
    g = AL.evaluate(quad, res)["gap"]
    assert np.array_equal([r["gap"] for r in out["eval"]], g)


def test_horizons_and_phases_use_independent_noise(quad):
    cfg = _cfg(gammas=(0.1,))
    a = PC.run_task(quad, quad.facts(), cfg, "fb-gvi", 2, 7)
    b = PC.run_task(quad, quad.facts(), _cfg(gammas=(0.1,), horizons=(7,)), "fb-gvi", 2, 7)
    #  same key => same numbers (deterministic given the master seed)
    assert [r["gap"] for r in a["tuning"]] == [r["gap"] for r in b["tuning"]]
    #  the K=7 tuning noise is not the eval noise: compare the first-iteration draws
    t = RNG.stream(0, "tune", 2, 7, 0).standard_normal(8)
    e = RNG.stream(0, "eval", 2, 7, 0).standard_normal(8)
    assert not np.allclose(t, e)


def test_common_random_numbers_across_methods(quad):
    r"""Both methods consume one draw per seed and iteration from the same keyed streams, so at
    ``K = 1`` (where BW-FISTA's extrapolated point is ``mu_0``) the two first steps coincide."""
    cfg = _cfg(horizons=(1,), regimes=("tuned",), gammas=(0.3,))
    a = PC.run_task(quad, quad.facts(), cfg, "bw-fista", 2, 1)
    b = PC.run_task(quad, quad.facts(), cfg, "fb-gvi", 2, 1)
    ga = np.array([r["gap"] for r in a["eval"]])
    gb = np.array([r["gap"] for r in b["eval"]])
    ma = np.array([r["w2sq"] for r in a["eval"]])
    assert ga.shape == gb.shape and np.all(np.isfinite(ga))
    res_a = AL.run(quad, "bw-fista", [0.3 / quad.L] * 4, 1, oracle="stoch", m=2,
                   gens=RNG.streams(0, "eval", 2, 1, 4), seed_index=np.arange(4))
    res_b = AL.run(quad, "fb-gvi", [0.3 / quad.L] * 4, 1, oracle="stoch", m=2,
                   gens=RNG.streams(0, "eval", 2, 1, 4), seed_index=np.arange(4))
    #  the means coincide exactly (same noise, same step); only the backward steps differ
    assert np.array_equal(res_a.b, res_b.b)
    assert np.all(np.isfinite(ma))


def test_deterministic_mode_one_run_per_step(quad):
    cfg = _cfg(oracle="det", horizons=(15,))
    out = PC.run_task(quad, quad.facts(), cfg, "bw-fista", None, 15)
    assert len(out["tuning"]) == len(cfg.gammas) and len(out["eval"]) == 2
    res = AL.run(quad, "bw-fista", np.array(cfg.gammas) / quad.L, 15)
    assert np.array_equal([r["gap"] for r in out["tuning"]], AL.evaluate(quad, res)["gap"])
    th = [r for r in out["summary"] if r["regime"] == "theory"][0]
    assert th["h"] == pytest.approx(1 / quad.L)


def test_divergence_and_edge_flags(quad):
    cfg = _cfg(oracle="det", horizons=(60,), gammas=(0.5, 60.0, 600.0))
    out = PC.run_task(quad, quad.facts(), cfg, "fb-gvi", None, 60)
    sel = out["selection"][0]
    assert sel["j_star"] == 0 and sel["at_lower_edge"] and not sel["at_upper_edge"]
    assert sel["stats"][2] == float("inf")
    assert any(r["diverged"] for r in out["tuning"])


def test_theory_checks_quadratic_all_pass(quad):
    cfg = _cfg(horizons=(30,), batches=(1, 50))
    for method in ("bw-fista", "fb-gvi"):
        for m in cfg.batches:
            out = PC.run_task(quad, quad.facts(), cfg, method, m, 30)
            checks = out["checks"]
            assert checks, (method, m)
            assert all(c["status"] == "pass" for c in checks), checks
            assert all(c["measured_kind"] == "exact expectation" for c in checks)


def test_theory_checks_logistic(logi):
    cfg = _cfg(horizons=(40,), batches=(5,), n_eval=6)
    for method in ("bw-fista", "fb-gvi"):
        out = PC.run_task(logi, logi.facts(), cfg, method, 5, 40)
        checks = [c for c in out["checks"] if c["regime"] == "theory"]
        assert checks
        assert all(c["status"] == "pass" for c in checks), checks
        if method == "fb-gvi":
            assert checks[0]["metric"] == "min_gap"            # Diao Thm 5.7: best iterate
    det = _cfg(oracle="det", horizons=(40,))
    for method in ("bw-fista", "fb-gvi"):
        out = PC.run_task(logi, logi.facts(), det, method, None, 40)
        assert all(c["status"] == "pass" for c in out["checks"])
        assert {c["regime"] for c in out["checks"]} == {"tuned", "theory"}


def test_run_task_starts_from_the_initial_quadrature(logi):
    """With --jobs 1 one problem object serves every task: a rule refined by a wide run of an
    earlier task must not change the next task's numbers."""
    import copy
    P = copy.deepcopy(logi)
    facts = P.facts()
    cfg = _cfg(horizons=(9,), batches=(2,), n_tune=2, n_eval=2)
    a = PC.run_task(P, facts, cfg, "fb-gvi", 2, 9)
    P._set_rule(4 * P.quad_panels0)                  # as an earlier wide run would leave it
    P.n_refits = 3
    b = PC.run_task(P, facts, cfg, "fb-gvi", 2, 9)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]
    for k in a:
        assert strip(a[k]) == strip(b[k]), k
    sel = b["selection"][0]
    assert sel["quad_panels"] == P.quad_panels0 and sel["quad_refits"] == 0
    assert not sel["quad_capped"]


def test_run_all_caches(quad, tmp_path):
    cfg = _cfg(horizons=(5, 9))
    logs = []
    rows = PC.run_all(quad, cfg, tmp_path, log=logs.append)
    assert "0 task(s) cached, 4 to run" in logs[0]
    logs.clear()
    rows2 = PC.run_all(quad, cfg, tmp_path, log=logs.append)
    assert "4 task(s) cached, 0 to run" in logs[0]
    assert rows == rows2
    cfg2 = _cfg(horizons=(5, 9), n_eval=5)
    logs.clear()
    PC.run_all(quad, cfg2, tmp_path, log=logs.append)
    assert "0 task(s) cached" in logs[0]


def test_a_cache_file_cut_short_is_recomputed(quad, tmp_path):
    """Cache files are written through a temporary file and a rename; a file cut short anyway
    counts as missing, so an interrupted run still resumes."""
    cfg = _cfg(horizons=(5,))
    a = PC.run_all(quad, cfg, tmp_path, log=lambda *_: None)
    f = sorted((tmp_path / "cache").glob("*.json"))[0]
    f.write_text(f.read_text()[:2000])                   # what an interrupted plain write leaves
    logs = []
    b = PC.run_all(quad, cfg, tmp_path, log=logs.append)
    assert "1 task(s) cached, 1 to run" in logs[0]
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]
    for k in a:
        assert strip(a[k]) == strip(b[k]), k
    assert not list((tmp_path / "cache").glob("*.tmp"))


def test_parallel_equals_serial(quad, tmp_path):
    cfg = _cfg(horizons=(5, 9, 13))
    a = PC.run_all(quad, cfg, tmp_path / "a", jobs=1, log=lambda *_: None)
    b = PC.run_all(quad, cfg, tmp_path / "b", jobs=3, log=lambda *_: None)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]
    for k in a:
        assert strip(a[k]) == strip(b[k]), k


# ---------------------------------------------------------------- verdicts, floor, caching
def test_check_status_rules():
    st = PC.check_status
    assert st(1.0, 1.0, "exact") == "pass" and st(1.0 + 1e-6, 1.0, "exact") == "VIOLATION"
    assert st(1e-100, 2e-100, "exact") == "pass"            # no absolute tolerance anywhere
    assert st(3e-100, 2e-100, "exact") == "VIOLATION"
    assert st(1e-25, 1e-30, "det") == "unresolved"          # both below the float64 resolution
    assert st(1e-15, 1e-30, "det") == "VIOLATION"           # measured above the resolution
    assert st(1e-15, 1e-14, "det") == "pass"
    assert st(1.1, 1.0, "mc", se=0.05) == "inconclusive"
    assert st(1.2, 1.0, "mc", se=0.05) == "VIOLATION"
    assert st(float("inf"), 1.0, "mc", se=0.0) == "VIOLATION"


def test_noise_free_selection_on_the_quadratic(quad):
    from vi_bench import exact_quadratic as EX
    cfg = _cfg(horizons=(23,))
    out = PC.run_task(quad, quad.facts(), cfg, "bw-fista", 2, 23)
    sel = out["selection"][0]
    eg = EX.expected(quad, "bw-fista", np.array(cfg.gammas) / quad.L, 23, 2)["gap"][0]
    assert np.allclose(sel["exact_grid"], eg, rtol=1e-12)
    assert sel["j_exact"] == int(np.argmin(eg)) and sel["exact_best"] == pytest.approx(eg.min())
    assert sel["exact_at_selected"] >= sel["exact_best"]
    tuned = [r for r in out["summary"] if r["regime"] == "tuned"][0]
    assert tuned["exact_gap"] == pytest.approx(sel["exact_at_selected"], rel=1e-12)


def test_floor_flag(quad):
    #  exact oracle, K = 400 at h = 1/L: BW-FISTA's float64 gap is at the floor (~1e-29)
    cfg = _cfg(oracle="det", horizons=(400,), gammas=(0.5, 1.0))
    out = PC.run_task(quad, quad.facts(), cfg, "bw-fista", None, 400)
    sel = out["selection"][0]
    assert sel["at_floor"] and sel["n_at_floor"] == 2
    #  ... while the exact recursion resolves the true values and every check passes on them
    assert all(c["status"] == "pass" and c["measured"] < 1e-60 for c in out["checks"]
               if c["metric"] == "gap")


def test_code_change_invalidates_the_cache(quad, tmp_path, monkeypatch):
    cfg = _cfg(horizons=(5,))
    PC.run_all(quad, cfg, tmp_path, log=lambda *_: None)
    logs = []
    PC.run_all(quad, cfg, tmp_path, log=logs.append)
    assert "2 task(s) cached" in logs[0]
    monkeypatch.setattr(PC, "code_digest", lambda: "something-else")
    logs.clear()
    PC.run_all(quad, cfg, tmp_path, log=logs.append)
    assert "0 task(s) cached" in logs[0]


def test_momentum_override_is_checked_against_the_right_statement(quad):
    #  a' = 0 <= alpha: the convex statements cover the run, and hold
    cfg = _cfg(horizons=(30,), alpha_mom=0.0)
    out = PC.run_task(quad, quad.facts(), cfg, "bw-fista", 2, 30)
    th = [r for r in out["summary"] if r["regime"] == "theory"][0]
    assert th["h"] <= 1.0 / quad.L
    assert out["checks"] and all(c["status"] == "pass" for c in out["checks"])
    assert not any(c["metric"] == "lift_dist2" for c in out["checks"])   # alpha' = 0
    #  a' > alpha: nothing covers the run, so nothing is checked, and the note says so
    cfg = _cfg(horizons=(30,), alpha_mom=2.0)
    out = PC.run_task(quad, quad.facts(), cfg, "bw-fista", 2, 30)
    assert out["checks"] == []
    th = [r for r in out["summary"] if r["regime"] == "theory"][0]
    assert "no guarantee covers" in th["theory_note"]
    #  FB-GVI ignores the override
    out = PC.run_task(quad, quad.facts(), cfg, "fb-gvi", 2, 30)
    assert out["checks"]
