r"""Command line: ``python -m vi_bench {run,report,info,paper} ...`` (see ``README.md``)."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from . import problems as PR
from . import protocol as PC
from . import theory as TH

CODE_ROOT = Path(__file__).resolve().parents[1]
RESULTS = CODE_ROOT / "results"

#  the horizons of the paper's runs (log-spaced, 10 .. 1e5)
PAPER_HORIZONS = (10, 19, 37, 72, 139, 268, 518, 1000, 1930, 3730, 7247, 13803, 26709, 51680,
                  100000)

PRESETS = {
    #  a few seconds: CI / plumbing
    "smoke": dict(horizons=(5, 20), n_tune=2, n_eval=3, batches=(1, 10), gamma_min=1e-3,
                  gamma_per_decade=2),
    #  under a minute on one process
    "quick": dict(horizons=(10, 30, 100, 300, 1000), n_tune=4, n_eval=8, batches=(1, 10, 100),
                  gamma_min=1e-4, gamma_per_decade=4),
    #  the paper's runs: 8 steps per decade (BW-FISTA's best stochastic step sits in a sharp
    #  valley) down to hL = 1e-8 (the logistic's best step at K = 1e5, m = 1 is 4e-6)
    "full": dict(horizons=PAPER_HORIZONS, n_tune=8, n_eval=16, batches=(1, 10, 100, 1000),
                 gamma_min=1e-8, gamma_per_decade=8),
}


def _add_common_problem_args(p):
    g = p.add_argument_group("problem")
    g.add_argument("--problem", choices=("quadratic", "logistic"), required=True,
                   help="(a) quadratic potential, strongly convex; (b) logistic regression with "
                        "a flat prior, convex only")
    g.add_argument("--d", type=int, default=None, help="dimension (quadratic 8, logistic 10)")
    g.add_argument("--kappa", type=float, default=1e4, help="quadratic: condition number of Q")
    g.add_argument("--normalization", choices=PR.NORMALIZATIONS, default="fixed_L",
                   help="quadratic: fixed_L (L = 1, spec(Sigma*) = [1, kappa], the paper's "
                        "normalization) or unit_alpha (alpha = 1, L = kappa)")
    g.add_argument("--center", type=float, default=None,
                   help="quadratic: c = center * 1 (default 0.3 with fixed_L, the paper's "
                        "setting; 0.5 with unit_alpha)")
    g.add_argument("--basis-seed", type=int, default=0, help="quadratic: eigenbasis of Q")
    g.add_argument("--n-data", type=int, default=20, help="logistic: number of data points n")
    g.add_argument("--data-seed", type=int, default=0,
                   help="logistic: first data seed tried (Diao et al.'s data generation)")
    g.add_argument("--no-screen", action="store_true",
                   help="logistic: fail instead of moving to the next seed when the data are "
                        "(nearly) separable")
    g.add_argument("--min-margin", type=float, default=1e-3,
                   help="logistic: smallest admissible Gordan margin of the data")
    g.add_argument("--feature-scale", type=float, default=0.0281, metavar="S",
                   help="logistic: draw the last feature with standard deviation S, before the "
                        "normalization (L = 1/4) and the labels; kappa_loc ~ 1/S^2: 1e4 at the "
                        "default 0.0281 (the experiment), 1e3 at 0.0908, 99 at 1 (Diao et al.'s "
                        "data)")
    g.add_argument("--init-scale", type=float, default=1.0, help="mu_0 = N(0, s^2 I)")


def make_problem(args):
    """The problem of the CLI arguments, and the keyword arguments that rebuild it (``problem_kw``
    of ``config.json``; options left unset take the class defaults)."""
    kw = dict(d=args.d, init_scale=args.init_scale)
    if args.problem == "quadratic":
        center = args.center if args.center is not None else (
            0.3 if args.normalization == "fixed_L" else 0.5)
        kw.update(kappa=args.kappa, center=center, basis_seed=args.basis_seed,
                  normalization=args.normalization)
    else:
        kw.update(n=args.n_data, data_seed=args.data_seed, screen=not args.no_screen,
                  min_margin=args.min_margin, feature_scale=args.feature_scale)
    kw = {k: v for k, v in kw.items() if v is not None}
    return PR.make_problem(args.problem, **kw), kw


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m vi_bench",
                                 description="BW-FISTA vs FB-GVI for Gaussian VI: fresh-run, "
                                             "last-iterate benchmark with theory checks.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run an experiment (tuning + held-out evaluation + checks)")
    _add_common_problem_args(r)
    g = r.add_argument_group("oracle and protocol")
    g.add_argument("--oracle", choices=("det", "stoch"), default="stoch",
                   help="exact expectations or the Hessian Monte Carlo oracle")
    g.add_argument("--batch", type=int, nargs="+", default=None, metavar="M",
                   help="Monte Carlo batch sizes m (oracle calls per iteration)")
    g.add_argument("--methods", nargs="+", default=["bw-fista", "fb-gvi"],
                   choices=("bw-fista", "fb-gvi", "bw-fista-q0"),
                   help="bw-fista uses the Chambolle-Pock weights with q = alpha h; "
                        "bw-fista-q0 is the ablation with q = 0")
    g.add_argument("--horizons", type=int, nargs="+", default=None, metavar="K",
                   help="iteration budgets; every one is a fresh run")
    g.add_argument("--n-tune", type=int, default=None, help="tuning seeds per (step, horizon)")
    g.add_argument("--n-eval", type=int, default=None, help="held-out seeds per horizon")
    g.add_argument("--gammas", type=float, nargs="+", default=None,
                   help="explicit step grid in units of 1/L (overrides --gamma-min)")
    g.add_argument("--gamma-min", type=float, default=None,
                   help="smallest h L of the log grid up to 1")
    g.add_argument("--gamma-per-decade", type=int, default=None,
                   help="points per decade of that grid")
    g.add_argument("--tune-stat", choices=("mean", "median"), default="mean",
                   help="statistic of the tuning seeds' gaps that selects the step")
    g.add_argument("--regimes", nargs="+", choices=PC.REGIMES, default=list(PC.REGIMES),
                   help="held-out steps: tuned (selected on the grid), theory (prescribed by "
                        "the guarantee)")
    g.add_argument("--seed", type=int, default=0, help="master seed of all noise streams")
    g.add_argument("--n-track", type=int, default=40,
                   help="iterations tracked for best-iterate checks (FB-GVI, convex)")
    g.add_argument("--alpha-mom", type=float, default=None,
                   help="override the modulus alpha used in BW-FISTA's momentum (q = alpha h)")
    g = r.add_argument_group("theory")
    g.add_argument("--constants", choices=TH.CONSTANT_VARIANTS, default="manuscript",
                   help="manuscript: the paper's sigma_b^2 = 2L^2/m; sharp: the problem's own "
                        "constant")
    g = r.add_argument_group("execution")
    g.add_argument("--preset", choices=tuple(PRESETS), default="quick",
                   help="smoke (seconds), quick (under a minute) or full (the paper's runs): horizons, "
                        "seeds, batches and step grid; options override it")
    g.add_argument("--out", type=Path, default=None, help="output directory")
    g.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    g.add_argument("--split", action="store_true",
                   help="split the costliest tasks into blocks of runs spread over the --jobs "
                        "workers (same numbers; DIR/blocks/ keeps finished blocks for a restart)")
    g.add_argument("--force", action="store_true", help="ignore cached task results")
    g.add_argument("--no-figures", action="store_true", help="skip the report's figures")

    p = sub.add_parser("report", help="rebuild report.md and the figures of a finished run")
    p.add_argument("out", type=Path, help="run directory")
    p.add_argument("--no-figures", action="store_true", help="skip the figures")

    f = sub.add_parser("paper", help="the paper's panels from finished runs: one per run "
                                     "(exact oracle) or per batch size (Monte Carlo)")
    f.add_argument("runs", type=Path, nargs="+", help="run directories")
    f.add_argument("--out", type=Path, default=None,
                   help="output directory (default: RUN/paper_figures for each run)")
    f.add_argument("--companion", type=Path, default=None,
                   help="a run of the same problem, oracle and seeds that supplies BW-FISTA or "
                        "FB-GVI to a run that lacks one (e.g. an --alpha-mom run)")

    i = sub.add_parser("info", help="print the problem's constants and the theory steps")
    _add_common_problem_args(i)
    i.add_argument("--batch", type=int, nargs="+", default=[1, 10, 100])
    i.add_argument("--horizons", type=int, nargs="+", default=[10, 100, 1000])
    i.add_argument("--constants", choices=TH.CONSTANT_VARIANTS, default="manuscript")
    return ap


def config_from_args(args) -> PC.Config:
    pre = PRESETS[args.preset]
    stoch = args.oracle == "stoch"
    gmin = args.gamma_min if args.gamma_min is not None else pre["gamma_min"]
    gpd = args.gamma_per_decade if args.gamma_per_decade is not None else pre["gamma_per_decade"]
    gammas = tuple(args.gammas) if args.gammas else PC.default_gammas(gmin, gpd)
    return PC.Config(
        problem=args.problem, problem_kw={}, oracle=args.oracle,
        batches=tuple(args.batch or pre["batches"]) if stoch else (),
        methods=tuple(args.methods), horizons=tuple(args.horizons or pre["horizons"]),
        gammas=gammas, n_tune=args.n_tune or pre["n_tune"], n_eval=args.n_eval or pre["n_eval"],
        tune_stat=args.tune_stat, constants=args.constants,
        master_seed=args.seed, regimes=tuple(args.regimes), n_track=args.n_track,
        alpha_mom=args.alpha_mom).validate()


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                        for k, v in r.items()})


def theory_table(problem, cfg: PC.Config) -> list[dict]:
    """The theory step and its bound for every ``(method, m, K)`` (``problem.json``)."""
    facts = problem.facts()
    out = []
    for m in cfg.batch_list():
        c = TH.make_consts(facts, m, cfg.constants)
        for method in cfg.methods:
            cm, note = PC.momentum_consts(method, c, cfg.alpha_mom)
            for K in cfg.horizons:
                st = PC.theory_step_for(method, cm if cm is not None else c, int(K))
                out.append(dict(method=method, m=m or 0, K=int(K), h=st.h, gamma=st.h * c.L,
                                bound=st.bound, metric=st.metric, source=st.source,
                                note="; ".join(x for x in (st.note, note) if x), cap=st.cap))
    return out


def cmd_run(args):
    problem, pkw = make_problem(args)
    cfg = config_from_args(args)
    cfg.problem_kw = pkw
    tag = f"{args.problem}_{args.oracle}_{args.preset}_{cfg.digest()}"
    out = args.out or (RESULTS / tag)
    out.mkdir(parents=True, exist_ok=True)
    facts = problem.facts()
    consts = {str(m or 0): TH.make_consts(facts, m, cfg.constants).as_dict()
              for m in cfg.batch_list()}
    meta = dict(config=cfg.as_dict(), digest=cfg.digest(), code=PC.code_digest(),
                preset=args.preset,
                argv=sys.argv[1:], started=time.strftime("%Y-%m-%d %H:%M:%S"),
                python=platform.python_version(), numpy=np.__version__)
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    (out / "problem.json").write_text(json.dumps(dict(facts=facts, constants=consts,
                                                      theory_steps=theory_table(problem, cfg)),
                                                 indent=2, default=float))
    kloc = f", kappa_loc={facts['kappa_loc']:.4g}" if "kappa_loc" in facts else ""
    print(f"[vi_bench] {args.problem} ({args.oracle}), L={problem.L:.4g}, alpha={problem.alpha:.4g}"
          f"{kloc}, R={facts['R']:.4g}, gap0={facts['gap0']:.4g} -> {out}")
    t0 = time.time()
    if args.split and args.jobs > 1:
        from . import blocks as BL
        BL.run_local(problem, cfg, out, meta, jobs=args.jobs, force=args.force)
        rows = PC.run_all(problem, cfg, out, jobs=1)          # every task is cached: merge only
    else:
        rows = PC.run_all(problem, cfg, out, jobs=args.jobs, force=args.force)
    for name, r in rows.items():
        _write_csv(out / f"{name}.csv", r)
    (out / "results.json").write_text(json.dumps(rows, default=float))
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["seconds"] = time.time() - t0
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    from . import report
    report.build(out, figures=not args.no_figures)
    print(f"[vi_bench] done in {time.time() - t0:.0f}s: {out / 'report.md'}")


def cmd_report(args):
    from . import report
    report.build(args.out, figures=not args.no_figures)
    print(f"[vi_bench] {args.out / 'report.md'}")


def cmd_paper(args):
    from . import paper_figures as PF
    try:
        runs = [PF.Run(r) for r in args.runs]
    except FileNotFoundError as e:
        raise SystemExit(f"[vi_bench] {e}")
    stems = [PF.stem(r.cfg) for r in runs]
    clash = args.out is not None and len(set(stems)) < len(stems)
    for r in runs:
        try:
            res = PF.make(r.path, out=args.out, companion=args.companion,
                          name=r.path.name if clash else None)
        except (FileNotFoundError, ValueError) as e:
            raise SystemExit(f"[vi_bench] {e}")
        print(f"[vi_bench] {r.path} -> {res['out']}")
        for f in res["files"]:
            print(f"    {f}")
        for m, c in res.get("checks", {}).items():
            at = (f" at K = {c['k_at_max']}, tolerance there {c['tolerance_at_max']:.1e}"
                  if c.get("k_at_max") is not None else "")
            print(f"    {m}: h = 1/L trajectory vs the run's {c['n']} values at h = 1/L: "
                  f"{'ok' if c['ok'] else 'MISMATCH'} (max rel. diff above resolution "
                  f"{c['max_rel_above_resolution']:.1e}{at})")
        if "ylim" in res:
            print(f"    axes: K in {res['xlim']}, gap in {res['ylim']}")
        if any(not c["ok"] for c in res.get("checks", {}).values()):
            raise SystemExit("[vi_bench] a recomputed trajectory does not match its run")


def cmd_info(args):
    problem, _ = make_problem(args)
    facts = problem.facts()
    print(json.dumps(facts, indent=2, default=float))
    for m in [None] + list(args.batch):
        c = TH.make_consts(facts, m, args.constants)
        print(f"\n== {'exact oracle' if m is None else f'm = {m}'}: sigma^2={c.sigma2:.4g} "
              f"zeta(T0)={c.zeta0:.4g} sigmabar^2={c.sigmabar2:.4g}")
        for K in args.horizons:
            for method in ("bw-fista", "fb-gvi"):
                st = PC.theory_step_for(method, c, K)
                print(f"  K={K:>6} {method:9s} hL={st.h * c.L:.3e} bound[{st.metric}]="
                      f"{st.bound:.3e}  ({st.source}) {st.note}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"run": cmd_run, "report": cmd_report, "info": cmd_info, "paper": cmd_paper}[args.cmd](args)


if __name__ == "__main__":
    main()
