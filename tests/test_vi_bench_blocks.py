r"""``vi_bench/blocks.py``: a task split into blocks of runs (to spread it over the local worker
processes) and reassembled equals ``protocol.run_task`` bit for bit, for both methods (FB-GVI's
tracked best iterate included), both oracles and both problems.
"""

from __future__ import annotations

import json

import pytest

from vi_bench import blocks as BL
from vi_bench import problems as PR
from vi_bench import protocol as PC


@pytest.fixture(scope="module")
def logi():
    return PR.LogisticProblem()


@pytest.fixture(scope="module")
def quad():
    return PR.QuadraticProblem()


def _cfg(**kw):
    base = dict(oracle="stoch", batches=(2,), horizons=(9,), n_tune=3, n_eval=4,
                gammas=(0.01, 0.1, 0.5, 1.0))
    base.update(kw)
    return PC.Config(**base).validate()


def _strip(out):
    ign = lambda k: k == "seconds" or k == "split" or k.startswith("quad_")
    return {name: [{k: v for k, v in r.items() if not ign(k)} for r in rows]
            for name, rows in out.items()}


def _split_run(problem, facts, cfg, method, m, K, spb, seb):
    tune = [BL.run_block(problem, cfg, s)
            for s in BL.plan_tune(problem, cfg, method, m, K, spb)]
    tune = [json.loads(json.dumps(b)) for b in tune]              # as stored on disk
    steps = BL.eval_steps(problem, facts, cfg, method, m, K, tune)
    evl = [json.loads(json.dumps(BL.run_block(problem, cfg, s)))
           for s in BL.plan_eval(cfg, method, m, K, steps, seb)]
    return BL.assemble(problem, facts, cfg, method, m, K, tune[::-1] + evl[::-1])


@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi"])
@pytest.mark.parametrize("spb,seb", [(1, 1), (3, 2), (4, 4)])
def test_split_task_equals_run_task_logistic_stoch(logi, method, spb, seb):
    cfg = _cfg()
    facts = logi.facts()
    ref = PC.run_task(logi, facts, cfg, method, 2, 9)
    got = _split_run(logi, facts, cfg, method, 2, 9, spb, seb)
    assert _strip(got) == _strip(ref)
    sel = got["selection"][0]
    assert sel["split"]["blocks"] == -(-4 // spb) + 2 * -(-4 // seb)
    if method == "fb-gvi":
        assert "min_tracked_gap" in got["eval"][0]


@pytest.mark.parametrize("method", ["bw-fista", "fb-gvi"])
def test_split_task_equals_run_task_logistic_det(logi, method):
    cfg = _cfg(oracle="det", batches=(), horizons=(15,))
    facts = logi.facts()
    ref = PC.run_task(logi, facts, cfg, method, None, 15)
    got = _split_run(logi, facts, cfg, method, None, 15, 2, 1)
    assert _strip(got) == _strip(ref)


def test_split_task_equals_run_task_quadratic(quad):
    cfg = _cfg(horizons=(23,))
    facts = quad.facts()
    for method in ("bw-fista", "fb-gvi"):
        ref = PC.run_task(quad, facts, cfg, method, 2, 23)
        got = _split_run(quad, facts, cfg, method, 2, 23, 2, 3)
        assert _strip(got) == _strip(ref)


def test_assembly_refuses_inconsistent_blocks(logi):
    cfg = _cfg()
    facts = logi.facts()
    tune = [BL.run_block(logi, cfg, s) for s in BL.plan_tune(logi, cfg, "bw-fista", 2, 9, 2)]
    steps = BL.eval_steps(logi, facts, cfg, "bw-fista", 2, 9, tune)
    evl = [BL.run_block(logi, cfg, s) for s in BL.plan_eval(cfg, "bw-fista", 2, 9, steps, 4)]
    with pytest.raises(ValueError, match="covered"):                 # a block missing
        BL.assemble(logi, facts, cfg, "bw-fista", 2, 9, tune[1:] + evl)
    bad = dict(evl[0], h=[evl[0]["h"][0] * (1 + 1e-15)])            # another tuned step
    with pytest.raises(AssertionError, match="steps differ"):
        BL.assemble(logi, facts, cfg, "bw-fista", 2, 9, tune + [bad] + evl[1:])


def test_config_round_trip_keeps_the_digest(tmp_path):
    cfg = _cfg(problem="logistic", problem_kw=dict(n=20, data_seed=0))
    meta = dict(config=cfg.as_dict(), digest=cfg.digest())
    back = BL.config_from_meta(json.loads(json.dumps(meta)))
    assert back.digest() == cfg.digest() and back == cfg


# --------------------------------------------------------------------------- run_local
def _cache_results(run_dir):
    out = {}
    for f in sorted((run_dir / "cache").glob("*.json")):
        blob = json.loads(f.read_text())
        out[f.stem] = (blob["digest"], blob["code"], _strip(blob["result"]))
    return out


def test_run_local_equals_run_all_and_resumes(tmp_path):
    """Whole tasks and split tasks in one local pool give run_all's cache; a deleted task is
    reassembled from the kept blocks without running anything."""
    cfg = _cfg(problem="logistic", horizons=(9, 15))
    P = BL.make_problem(cfg)
    meta = dict(config=cfg.as_dict(), digest=cfg.digest())
    ref_dir, dir_ = tmp_path / "ref", tmp_path / "split"
    PC.run_all(P, cfg, ref_dir, jobs=1, log=lambda *_: None)
    tasks = PC.tasks(cfg)
    plan = {t: ((1, 2) if i % 2 == 0 else None) for i, t in enumerate(tasks)}  # mixed
    st = BL.run_local(P, cfg, dir_, meta, jobs=2, plan=plan, log=lambda *_: None)
    assert sorted(st.values()) == ["split", "split", "whole", "whole"]
    assert _cache_results(dir_) == _cache_results(ref_dir)
    split_task = BL.task_name(*tasks[0])
    stamps = {f.name: f.stat().st_mtime_ns for f in (dir_ / "blocks").glob("*.json")}
    (dir_ / "cache" / f"{split_task}.json").unlink()
    st = BL.run_local(P, cfg, dir_, meta, jobs=2, plan=plan, log=lambda *_: None)
    assert st[split_task] == "split" and list(st.values()).count("cached") == 3
    assert {f.name: f.stat().st_mtime_ns for f in (dir_ / "blocks").glob("*.json")} == stamps
    assert _cache_results(dir_) == _cache_results(ref_dir)


def test_local_plan_splits_only_the_costly_tasks():
    cfg = _cfg(problem="logistic", batches=(1, 1000), horizons=(10, 100000))
    plan = BL.local_plan(cfg, PC.tasks(cfg), jobs=16)
    big = [t for t, p in plan.items() if p]
    assert big and all(t[1] == 1000 and t[2] == 100000 for t in big)
    target = sum(BL.task_cost(cfg, t) for t in plan) / (8 * 16)
    for t in big:
        spb, seb = plan[t]
        per_run = BL.task_cost(cfg, t) / (4 * 3 + 2 * 4)
        #  no block above the target, unless one step (tune) or one run (eval) already is
        assert spb * 3 * per_run <= max(target, 3 * per_run)
        assert seb * per_run <= max(target, per_run)
    cfg = _cfg(problem="logistic", oracle="det", batches=(), horizons=(10, 1000, 100000))
    plan = BL.local_plan(cfg, PC.tasks(cfg), jobs=16)
    assert {t[2] for t, p in plan.items() if p} == {100000} and all(
        p[0] < 4 for p in plan.values() if p)
