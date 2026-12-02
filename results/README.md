# Results

The paper's four runs and their panels, made with the code of this repository on an Apple M4 Max
with Python 3.13.5 and numpy 2.1.3 (`code` in each `config.json`, a hash of the numerical modules,
is `aebe8bd37be5`).

| run | made on | wall time | theory checks |
|---|---|---|---|
| `quadratic_det_full/` | 2026-11-29 | 52 s | 120, all pass |
| `quadratic_stoch_full/` | 2026-11-29 | 10 min | 180, all pass |
| `logistic_det_full/` | 2026-11-30 | 11 min | 60, all pass |
| `logistic_stoch_full/` | 2026-11-30 | 1.8 h | 133, all pass |

The four runs were recomputed after the theory steps and bounds of the code were updated to the
manuscript's theorems of 2026-11-29: the quadratic runs with `OUT=results_new_theorems JOBS=16
./rerun.sh quadratic_det quadratic_stoch paper`, then moved here, and the logistic runs with
`REDO=1 JOBS=16 ./rerun.sh logistic_det logistic_stoch paper`. Against the runs of 2026-11-22,
only the BW-FISTA theory step with batch gradients and the bounds of the theory checks changed;
everything else is bit-identical.

* `paper_figures/`: the panels of the four runs. The paper uses
  `<problem>_deterministic_last_only`, `<problem>_stochastic_last_m1` and
  `<problem>_stochastic_last_m100`; `paper_figures.json` records the axis limits and the
  trajectory checks.
* `rerun_quadratic.log` and `rerun_logistic.log`: the logs of these two commands.
* `rerun.log`: the log of the 2026-11-22 command, whose four runs have all been replaced since.
