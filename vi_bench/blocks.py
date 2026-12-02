r"""Run-level splitting of a benchmark task over local worker processes (``--jobs N --split``).

Every run of the protocol is a *fresh* run: the guarantees are about the last iterate of a
``K``-iteration run, so each ``(K, h, seed)`` is computed from ``mu_0``.  The runs of a task
``(method, m, K)`` are therefore independent: the tuning runs (one per grid step and tuning
seed) and the held-out runs (one per regime and held-out seed).  Only the held-out step of the
``tuned`` regime depends on other runs, through the selection.

A *block* is a set of runs:

* ``tune``: the grid steps ``js`` with every tuning seed (the rows of ``run_task``'s tuning
  batch that belong to these steps);
* ``eval``: one regime's step with the held-out seeds ``seeds``.

:func:`run_block` computes a block with the streams and code of ``protocol.run_task``.
:func:`assemble` hands the blocks to ``protocol.run_task`` itself: its two ``algorithms.run``
calls and their evaluations are replayed from the blocks, and the requested steps, seeds and
tracked iterations are checked against the blocks'.  So the rows, the selection, the summaries
and the theory checks come from the same code as an unsplit run.

Reproducibility.  On one machine, a split task equals the unsplit one bit for bit.  The
exception is a refined logistic quadrature: one rule serves all the rows of a call, so a wide
run in another block moves the last bits (~1e-16 relative).

This module is outside ``protocol._COMPUTE_MODULES``: it changes no number, so tasks assembled
from blocks carry the digest of the numerical code, plus a ``split`` record (the number of
blocks, this module's digest, the machine).  :func:`run_local` spreads a run's costliest tasks
over the worker processes block by block (``run.sh run ... --jobs N --split``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import algorithms as AL
from . import problems as PR
from . import protocol as PC
from . import rng as RNG
from . import theory as TH

METRICS = ("gap", "w2sq", "lift_dist2")


def blocks_digest() -> str:
    """Hash of this module (recorded with every assembled task)."""
    return hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:12]


def task_name(method: str, m, K) -> str:
    return f"{method}_m{m or 0}_K{int(K)}"


# ---------------------------------------------------------------- configuration
def config_from_meta(meta: dict) -> PC.Config:
    """The run's ``Config`` from its ``config.json``; refuses a different configuration digest."""
    d = dict(meta["config"])
    for k, v in d.items():
        if isinstance(v, list):
            d[k] = tuple(v)
    cfg = PC.Config(**d).validate()
    if "digest" in meta and cfg.digest() != meta["digest"]:
        raise ValueError(f"config digest {cfg.digest()} != {meta['digest']} of config.json")
    return cfg


def make_problem(cfg: PC.Config):
    return PR.make_problem(cfg.problem, **cfg.problem_kw)


def step_grid(problem, cfg: PC.Config) -> np.ndarray:
    """``h = gamma / L``, computed as ``run_task`` does."""
    return np.asarray(cfg.gammas, dtype=float) / problem.L


def _track(problem, cfg: PC.Config, method: str, K: int):
    if cfg.stoch and method == "fb-gvi" and problem.alpha == 0:
        return PC._track_points(K, cfg.n_track)               # as in run_task
    return None


# ---------------------------------------------------------------- planning
def plan_tune(problem, cfg: PC.Config, method: str, m, K: int, steps_per_block: int) -> list:
    h = step_grid(problem, cfg)
    J = len(h)
    out = []
    for lo in range(0, J, steps_per_block):
        js = list(range(lo, min(J, lo + steps_per_block)))
        out.append(dict(id=f"{task_name(method, m, K)}_tune_{lo:03d}-{js[-1]:03d}",
                        task=[method, m, int(K)], phase="tune", js=js,
                        h=[float(x) for x in h[js]]))
    return out


def eval_steps(problem, facts: dict, cfg: PC.Config, method: str, m, K: int,
               tune_blocks: list) -> dict:
    """The held-out step of every regime, from the tuning blocks (``run_task``'s selection)."""
    J = len(cfg.gammas)
    S = int(cfg.n_tune) if cfg.stoch else 1
    T = _gather(tune_blocks, J * S, lambda b: _tune_rows(b, S))
    j_star = int(np.argmin(PC._stat(T["gap"].reshape(J, S), cfg.tune_stat)))
    gam = np.asarray(cfg.gammas, dtype=float)
    c = TH.make_consts(facts, m if cfg.stoch else None, cfg.constants)
    cm, _ = PC.momentum_consts(method, c, cfg.alpha_mom)
    th = PC.theory_step_for(method, cm if cm is not None else c, int(K))
    return {reg: (float(gam[j_star] / problem.L) if reg == "tuned" else float(th.h))
            for reg in cfg.regimes}


def plan_eval(cfg: PC.Config, method: str, m, K: int, steps: dict, seeds_per_block: int) -> list:
    Se = int(cfg.n_eval) if cfg.stoch else 1
    out = []
    for reg in cfg.regimes:
        for lo in range(0, Se, seeds_per_block):
            seeds = list(range(lo, min(Se, lo + seeds_per_block)))
            out.append(dict(id=f"{task_name(method, m, K)}_eval_{reg}_{lo:02d}-{seeds[-1]:02d}",
                            task=[method, m, int(K)], phase="eval", regime=reg, seeds=seeds,
                            h=[float(steps[reg])]))
    return out


# ---------------------------------------------------------------- one block
def run_block(problem, cfg: PC.Config, spec: dict) -> dict:
    """The runs of one block, exactly as ``run_task``'s batch computes them."""
    method, m, K = spec["task"][0], spec["task"][1], int(spec["task"][2])
    stoch = cfg.stoch
    h = np.asarray(spec["h"], dtype=float)
    kw = dict(alpha_mom=cfg.alpha_mom, cap=cfg.cap)
    if hasattr(problem, "reset_quadrature"):
        problem.reset_quadrature()
    t0, c0 = time.time(), time.process_time()
    track, gens, si = None, None, None
    if spec["phase"] == "tune":
        hr = np.repeat(h, int(cfg.n_tune)) if stoch else h
        if stoch:
            gens = RNG.streams(cfg.master_seed, "tune", m, K, int(cfg.n_tune))
            si = np.tile(np.arange(int(cfg.n_tune)), len(h))
    elif spec["phase"] == "eval":
        track = _track(problem, cfg, method, K)
        seeds = list(spec["seeds"])
        hr = np.repeat(h, len(seeds)) if stoch else h
        if stoch:
            allg = RNG.streams(cfg.master_seed, "eval", m, K, int(cfg.n_eval))
            gens, si = [allg[s] for s in seeds], np.arange(len(seeds))
    else:
        raise ValueError(f"unknown phase {spec['phase']!r}")
    n = len(hr)
    if n == 1:
        #  a one-row batch takes numpy's matrix-vector path, whose rounding differs from the
        #  matrix-matrix path of run_task's batches: run the row twice, keep the first
        hr = np.repeat(hr, 2)
        si = None if si is None else np.repeat(si, 2)
    if stoch:
        res = AL.run(problem, method, hr, K, oracle="stoch", m=m, gens=gens, seed_index=si,
                     track_k=track, **kw)
    else:
        res = AL.run(problem, method, hr, K, track_k=track, **kw)
    ev = AL.evaluate(problem, res)
    out = dict(id=spec["id"], task=list(spec["task"]), phase=spec["phase"],
               h=[float(x) for x in h], iters=[int(x) for x in res.iters[:n]],
               diverged=[bool(x) for x in ev["diverged"][:n]])
    for k in METRICS + ("min_tracked_gap",):
        if k in ev:
            out[k] = [float(x) for x in ev[k][:n]]
    for k in ("js", "regime", "seeds"):
        if k in spec:
            out[k] = spec[k]
    out["quad"] = problem.quad_stats() if hasattr(problem, "quad_stats") else None
    out.update(seconds=time.time() - t0, cpu=time.process_time() - c0,
               machine=platform.machine(), python=platform.python_version(),
               numpy=np.__version__)
    return out


# ---------------------------------------------------------------- assembly
def _tune_rows(b, S):
    return [j * S + s for j in b["js"] for s in range(S)]


def _gather(blocks: list, n: int, rows_of) -> dict:
    """Arrays over the ``n`` runs of one ``algorithms.run`` call of ``run_task``."""
    out = {k: np.full(n, np.nan) for k in METRICS + ("h",)}
    out["iters"] = np.full(n, -1, dtype=int)
    out["diverged"] = np.zeros(n, dtype=bool)
    tracked = [b for b in blocks if "min_tracked_gap" in b]
    if tracked:
        out["min_tracked_gap"] = np.full(n, np.nan)
    seen = np.zeros(n, dtype=int)
    for b in blocks:
        rows = rows_of(b)
        if len(rows) != len(b["gap"]):
            raise ValueError(f"block {b['id']}: {len(b['gap'])} runs for {len(rows)} rows")
        seen[rows] += 1
        hb = np.asarray(b["h"], dtype=float)
        out["h"][rows] = np.repeat(hb, len(rows) // len(hb))
        for k in METRICS + (("min_tracked_gap",) if tracked else ()):
            out[k][rows] = b[k]
        out["iters"][rows] = b["iters"]
        out["diverged"][rows] = b["diverged"]
    if np.any(seen != 1):
        raise ValueError(f"rows covered {sorted(set(seen.tolist()))} times, expected exactly once")
    return out


@contextlib.contextmanager
def _replay(calls: list):
    """``algorithms.run`` / ``evaluate`` return the gathered blocks, in call order."""
    orig_run, orig_eval = AL.run, AL.evaluate
    queue = list(calls)
    pending = {}

    def fake_run(problem, method, h, K, *, oracle="det", m=None, gens=None, seed_index=None,
                 alpha_mom=None, track_k=None, cap=1e8):
        want, si, tk = queue.pop(0)
        h = np.atleast_1d(np.asarray(h, dtype=float))
        if not np.array_equal(h, want["h"]):
            raise AssertionError("requested steps differ from the blocks' "
                                 f"(max rel {np.nanmax(np.abs(h / want['h'] - 1)):.1e})")
        if si is not None and not np.array_equal(np.asarray(seed_index), si):
            raise AssertionError("requested seeds differ from the blocks'")
        if (tk is None) != (track_k is None) or (tk is not None
                                                  and not np.array_equal(tk, track_k)):
            raise AssertionError("tracked iterations differ from the blocks'")
        res = AL.RunResult(b=None, A=None, alive=~want["diverged"], iters=want["iters"],
                           oracle_calls=int(K))
        pending[id(res)] = want
        return res

    def fake_eval(problem, res):
        w = pending.pop(id(res))
        out = {k: w[k] for k in METRICS}
        out["diverged"] = w["diverged"].copy()
        if "min_tracked_gap" in w:
            out["min_tracked_gap"] = w["min_tracked_gap"]
        return out

    AL.run, AL.evaluate = fake_run, fake_eval
    try:
        yield
    finally:
        AL.run, AL.evaluate = orig_run, orig_eval
    if queue:
        raise AssertionError(f"{len(queue)} replayed call(s) not used")


def assemble(problem, facts: dict, cfg: PC.Config, method: str, m, K: int,
             blocks: list) -> dict:
    """The task's result, as ``protocol.run_task`` returns it, from its blocks."""
    stoch = cfg.stoch
    J = len(cfg.gammas)
    S = int(cfg.n_tune) if stoch else 1
    Se = int(cfg.n_eval) if stoch else 1
    regs = list(cfg.regimes)
    tune = [b for b in blocks if b["phase"] == "tune"]
    evl = [b for b in blocks if b["phase"] == "eval"]
    T = _gather(tune, J * S, lambda b: _tune_rows(b, S))
    E = _gather(evl, len(regs) * Se,
                lambda b: [regs.index(b["regime"]) * Se + s for s in b.get("seeds", [0])])
    track = _track(problem, cfg, method, int(K))
    calls = [(T, np.tile(np.arange(S), J) if stoch else None, None),
             (E, np.tile(np.arange(Se), len(regs)) if stoch else None, track)]
    with _replay(calls):
        out = PC.run_task(problem, facts, cfg, method, m, int(K))
    sel = out["selection"][0]
    quads = [b["quad"] for b in blocks if b.get("quad")]
    if quads:
        sel.update(quad_panels=max(q["quad_panels"] for q in quads),
                   quad_refits=sum(q["quad_refits"] for q in quads),
                   quad_max_sd=max(q["quad_max_sd"] for q in quads),
                   quad_capped=any(q["quad_capped"] for q in quads))
    sel["seconds"] = float(sum(b["seconds"] for b in blocks))
    sel["split"] = dict(blocks=len(blocks), code=blocks_digest(),
                        machines=sorted({f"{b['machine']} numpy {b['numpy']}" for b in blocks}))
    return out


def cache_record(cfg: PC.Config, result: dict) -> dict:
    """What ``protocol.run_all`` stores in ``cache/<task>.json``."""
    return dict(digest=cfg.digest(), code=PC.code_digest(), result=result)


# ---------------------------------------------------------------- worker processes
_W = {}


def _init_worker(meta: dict, facts: dict):
    cfg = config_from_meta(meta)
    _W.update(cfg=cfg, problem=make_problem(cfg), facts=facts)


def _work(spec: dict) -> dict:
    return run_block(_W["problem"], _W["cfg"], spec)


def _work_task(t) -> dict:
    return PC.run_task(_W["problem"], _W["facts"], _W["cfg"], *t)


# ---------------------------------------------------------------- local split execution
def _sizes(cfg: PC.Config) -> tuple:
    S = int(cfg.n_tune) if cfg.stoch else 1
    Se = int(cfg.n_eval) if cfg.stoch else 1
    return len(cfg.gammas), S, Se


def task_cost(cfg: PC.Config, t) -> float:
    """Iterations x batch x runs: what a task's time scales with."""
    J, S, Se = _sizes(cfg)
    return float(t[2]) * ((t[1] or 1) if cfg.stoch else 1) * (J * S + len(cfg.regimes) * Se)


def local_plan(cfg: PC.Config, todo: list, jobs: int, parts: int = 8) -> dict:
    r"""``{task: None}`` (run whole) or ``{task: (steps per tune block, seeds per eval block)}``.

    A task costing more than ``total / (parts * jobs)`` is split into blocks of about that cost
    at most, so that the costliest tasks no longer leave most workers idle at the end."""
    cost = {t: task_cost(cfg, t) for t in todo}
    target = sum(cost.values()) / (parts * max(1, jobs))
    J, S, Se = _sizes(cfg)
    plan = {}
    for t in todo:
        if jobs <= 1 or cost[t] <= target:
            plan[t] = None
            continue
        runs = max(1, int(target // (cost[t] / (J * S + len(cfg.regimes) * Se))))
        plan[t] = (max(1, min(J, runs // S)), max(1, min(Se, runs)))
    return plan


def run_local(problem, cfg: PC.Config, out_dir, meta: dict, jobs: int, force: bool = False,
              parts: int = 8, plan: dict | None = None, log=print) -> dict:
    r"""Run the uncached tasks of ``cfg`` on ``jobs`` local processes into ``out_dir/cache``.

    The costliest tasks (:func:`local_plan`) are split into blocks. Whole tasks and blocks share
    one process pool, costliest first, and a task's held-out blocks go first once its tuning
    blocks are in. A split task is assembled by :func:`assemble`, so it equals its unsplit
    value (bit for bit on one machine). Finished blocks are kept in ``out_dir/blocks/`` with the
    configuration and code digests, so an interrupted run resumes where it stopped.
    ``protocol.run_all`` then finds every task cached and only merges the rows. Returns
    ``{task name: "cached" | "whole" | "split"}``."""
    import heapq
    import itertools
    from concurrent.futures import FIRST_COMPLETED, wait

    out_dir = Path(out_dir)
    cache, bdir = out_dir / "cache", out_dir / "blocks"
    cache.mkdir(parents=True, exist_ok=True)
    bdir.mkdir(parents=True, exist_ok=True)
    digest, code = cfg.digest(), PC.code_digest()
    facts = problem.facts()
    t_start = time.time()

    def cached(t):
        blob = None if force else PC.read_json(cache / f"{task_name(*t)}.json")
        return blob is not None and blob.get("digest") == digest and blob.get("code") == code

    status = {}
    todo = []
    for t in PC.tasks(cfg):
        if cached(t):
            status[task_name(*t)] = "cached"
        else:
            todo.append(t)
    plan = dict(plan) if plan is not None else local_plan(cfg, todo, jobs, parts)
    have = {}
    if not force:
        for f in bdir.glob("*.json"):
            try:
                rec = json.loads(f.read_text())
            except ValueError:
                continue
            if rec.get("digest") == digest and rec.get("code") == code:
                have[rec["block"]["id"]] = rec["block"]
    n_split = sum(1 for t in todo if plan.get(t))
    log(f"[vi_bench] {len(status)} task(s) cached, {len(todo)} to run with {jobs} job(s): "
        f"{len(todo) - n_split} whole, {n_split} split into blocks ({len(have)} block(s) kept)")

    def save(t, result):
        PC.write_json(cache / f"{task_name(*t)}.json", cache_record(cfg, result))
        sel = result["selection"][0]
        nb = f", {sel['split']['blocks']} blocks" if "split" in sel else ""
        log(f"[vi_bench] {t[0]:12s} m={t[1] or '-':>5} K={t[2]:>6}  "
            f"gamma*={sel['gamma_star']:.2e}{' (edge)' if sel['at_lower_edge'] else ''}  "
            f"{sel['seconds']:.1f}s{nb}  (elapsed {time.time() - t_start:.0f}s)")

    heap, seq = [], itertools.count()
    state = {}

    def push(kind, x, rank, cost):
        heapq.heappush(heap, (rank, -cost, next(seq), kind, x))

    def unit_cost(t, n_runs):
        return float(t[2]) * ((t[1] or 1) if cfg.stoch else 1) * n_runs

    def advance(t):
        """Plan the held-out blocks or assemble, as far as the finished blocks allow."""
        st = state[t]
        if st["eval"] is None and all(s["id"] in st["done"] for s in st["tune"]):
            tune = [st["done"][s["id"]] for s in st["tune"]]
            steps = eval_steps(problem, facts, cfg, t[0], t[1], t[2], tune)
            st["eval"] = plan_eval(cfg, t[0], t[1], t[2], steps, plan[t][1])
            for s in st["eval"]:
                b = st["done"].get(s["id"])
                if b is None or b["h"] != s["h"]:
                    st["done"].pop(s["id"], None)
                    push("block", s, 0, unit_cost(t, len(s["seeds"])))
        if st["eval"] is not None and all(s["id"] in st["done"] for s in st["eval"]):
            blocks = [st["done"][s["id"]] for s in st["tune"] + st["eval"]]
            save(t, assemble(problem, facts, cfg, t[0], t[1], t[2], blocks))
            status[task_name(*t)] = "split"
            del state[t]

    for t in todo:
        if not plan.get(t):
            push("task", t, 1, task_cost(cfg, t))
            continue
        specs = plan_tune(problem, cfg, t[0], t[1], t[2], plan[t][0])
        state[t] = dict(tune=specs, eval=None, done={})
        for s in specs:
            if s["id"] in have and have[s["id"]]["h"] == s["h"]:
                state[t]["done"][s["id"]] = have[s["id"]]
            else:
                push("block", s, 1, unit_cost(t, len(s["js"]) * _sizes(cfg)[1]))
        for s_id, b in have.items():                     # held-out blocks of an earlier try
            if s_id.startswith(task_name(*t) + "_eval_"):
                state[t]["done"][s_id] = b
        advance(t)

    blocks_done = 0
    inflight = {}
    ex = ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker, initargs=(meta, facts))
    try:
        def top_up():
            while heap and len(inflight) < jobs:
                _, _, _, kind, x = heapq.heappop(heap)
                inflight[ex.submit(_work_task if kind == "task" else _work, x)] = (kind, x)

        top_up()
        while inflight:
            finished, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for fut in finished:
                kind, x = inflight.pop(fut)
                res = fut.result()                  # an error stops the run; done work is kept
                if kind == "task":
                    save(tuple(x), res)
                    status[task_name(*x)] = "whole"
                    continue
                t = (x["task"][0], x["task"][1], int(x["task"][2]))
                res = json.loads(json.dumps(res))    # as stored, as a restart would read it
                PC.write_json(bdir / f"{x['id']}.json", dict(digest=digest, code=code, block=res))
                blocks_done += 1
                state[t]["done"][x["id"]] = res
                log(f"[vi_bench]   block {x['id']}  {res['seconds']:.0f}s  ({blocks_done} done, "
                    f"{len(heap)} queued, elapsed {time.time() - t_start:.0f}s)")
                advance(t)
            top_up()
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown()
    if state:
        raise RuntimeError(f"unfinished split tasks: {sorted(task_name(*t) for t in state)}")
    return status
