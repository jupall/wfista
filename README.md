# An Accelerated Proximal Gradient Method for Wasserstein Space

Code and results for the experiments of the paper: BW-FISTA against FB-GVI for Gaussian
variational inference.

---

## Introduction:
Gaussian variational inference (VI) approximates a target π ∝ exp(−V) by the Gaussian μ that
minimizes F(μ) = E_μ[V] − Ent(μ), a composite problem over the Bures–Wasserstein space [1]. The
paper lifts this problem to the space of affine transport maps, where accelerated proximal
gradient methods [2, 3] apply. Its **BW-FISTA** handles the entropy with an exact proximal 
step, improving over the forward-backward method **FB-GVI** [1] both with deterministic and 
stochastic oracles.

This repository contains:
- BW-FISTA and FB-GVI for Gaussian VI, batched over runs, with exact or batch gradients;
- the paper's two experiments, with their tuning protocol and theory checks;
- the paper's runs and panels, rerun with one command.

## The paper's guarantees:
The code checks BW-FISTA against the paper's two theorems, called *Thm A* and *Thm B* here. They
hold for a potential V that is L-smooth and ℓ-strongly convex. Consider μ₀ = N(0, I), a minimizer μ⋆, R = W₂(μ₀, μ⋆) and q = ℓh, then:

- **Thm A**, the deterministic W-FISTA guarantee: with exact gradients and a step 0 < h ≤ 1/L,
  for every k ≥ 1,

  F(μ_k) − F(μ⋆) ≤ 8R²/(h(k+1)²) · e^(−(k+1)√q/2).

- **Thm B**, the stochastic W-FISTA guarantee: with an unbiased gradient oracle whose variance
  at T is at most σ²ζ(T)², and a step 0 < h ≤ 1/(2L) such that h ≤ 1/(2σk√k), or ℓ > 0 and
  h ≤ ℓ³/(64σ⁴), for every k ≥ 1,

  E[F(μ_k) − F(μ⋆)] ≤ 8R²/(h(k+1)²) · e^(−(k+1)√q/2) + 2σ̄²h · min{k, 1/√q},

  where σ̄² = 2σ²[(ζ(T₀) + R)² + R²], and min{k, 1/√q} = k when ℓ = 0. The first term is
  Thm A's accelerated rate; the second is due to the noise.

For Gaussian VI, the paper's oracle at T(x) = b + Ax is ∇V(T(ξ)) + sym(∇²V(T(ξ))A)x, with
ξ ~ N(0, I) and sym(M) = (M + Mᵀ)/2, for which σ² = 2L² and ζ(T) = ‖A‖_F. The experiments
average it over a batch of m draws, so σ² = 2L²/m, and start from ζ(T₀) = √d.

The *theory step* is the step the theorems prescribe at the horizon K. With exact gradients it
is h = 1/L, since Thm A's bound decreases in h. With batch gradients, it is the step that
minimizes Thm B's bound at k = K among those the theorem allows.

## The two experiments:
Both start from μ₀ = N(0, I):
- **(a) Quadratic potential:** a Gaussian target in d = 8 with condition number κ = L/ℓ = 10⁴
  (L = 1, ℓ = 10⁻⁴). Strongly convex, with every expectation in closed form.
- **(b) Bayesian logistic regression with a flat prior:** the data of [1] (d = 10, n = 20), the
  last feature drawn with standard deviation 0.0281, so that the condition number at the optimum
  is ≈ 10⁴ (L = 1/4). Convex only (ℓ = 0); a linear program certifies that the data are not
  linearly separable, so μ⋆ exists.


Each method runs with the exact gradient oracle and with batch oracles averaging m = 1, 10,
100 or 1000 samples. For each m and each of 15 horizons K from 10 to 10⁵, a run is a fresh
K-iteration run from μ₀, and only its last iterate counts. The step size is tuned on a log grid,
by the mean last-iterate gap over 8 seeds; the tuned step and the theory step are then evaluated
on 16 held-out seeds and checked against every guarantee whose conditions they meet: Thm A or
Thm B for BW-FISTA, and those of [1] for FB-GVI. On the quadratic, the BW-FISTA checks also bound
the squared distance ‖T_K − T⋆‖² by 2/ℓ times the bound on the gap, which follows from strong
convexity.

| | Exact gradients | Batch, m = 1 | Batch, m = 100 |
|:-:|:-:|:-:|:-:|
| (a) | ![(a), exact gradients](results/paper_figures/quadratic_deterministic_last_only.png) | ![(a), m = 1](results/paper_figures/quadratic_stochastic_last_m1.png) | ![(a), m = 100](results/paper_figures/quadratic_stochastic_last_m100.png) |
| (b) | ![(b), exact gradients](results/paper_figures/logistic_deterministic_last_only.png) | ![(b), m = 1](results/paper_figures/logistic_stochastic_last_m1.png) | ![(b), m = 100](results/paper_figures/logistic_stochastic_last_m100.png) |


## How to rerun the experiments:
```bash
pip install -r requirements.txt   # Python >= 3.10
pytest                            # 180 tests, ~30 s
./rerun.sh paper                  # redraw the panels from results/ (~2 min)
REDO=1 ./rerun.sh                 # recompute the four runs, then the panels (~2 h on 16 cores)
```

`./rerun.sh` runs the steps below in order, each a `vi_bench/run.sh run --preset full --split`
call, and keeps the finished runs in `results/` unless `REDO=1`:

| step | run | wall time |
|---|---|---|
| `quadratic_det` | (a), exact gradients | 48 s |
| `quadratic_stoch` | (a), Batch | 10 min |
| `logistic_det` | (b), exact gradients | 11 min |
| `logistic_stoch` | (b), Batch | 1.7 h |
| `paper` | the panels | 2 min |


## Important commands:
All commands run from the repository root through `vi_bench/run.sh`, a small wrapper around
`python -m vi_bench` that keeps numpy's linear algebra on one thread per process (the
parallelism comes from `--jobs`). Add `--help` to any command to list all its options;
`vi_bench/run.sh test` runs the test suite.

#### Run an experiment:
`run` runs one problem with one gradient type. For each method, batch size, and horizon, it
tunes the step size on a grid, evaluates the tuned step and the theory step on held-out seeds,
checks the guarantees, and writes everything to the output folder.

```bash
# the logistic problem with batch gradients: about 10 s on 8 cores
vi_bench/run.sh run --problem logistic --oracle stoch --preset quick --jobs 8 --split --out results/my_run
```

| option | what it does |
|---|---|
| `--problem quadratic` or `logistic` | chooses experiment (a) or (b) |
| `--oracle det` or `stoch` | uses exact gradients, or batch gradients averaging `m` samples |
| `--preset smoke`, `quick` or `full` | sets the size of the run (see below) |
| `--batch 1 10 100` | sets the batch sizes `m` (with `--oracle stoch`) |
| `--horizons 10 100 1000` | sets the iteration budgets `K`, each one a fresh run |
| `--jobs N --split` | runs on `N` worker processes; `--split` also cuts the longest tasks into blocks to keep every worker busy, without changing a single number |
| `--out DIR` | sets the output folder |
| `--force` | recomputes the tasks already cached in `DIR/cache/` |

`smoke` is a plumbing check of a few seconds, `quick` is the default and takes under half a
minute on one process, and `full` gives the paper's runs.

Running the same command again resumes an interrupted run where it stopped. The output folder
holds the raw results (`*.csv`, `results.json`), the problem's constants (`problem.json`) and a
report (`report.md` with its `figures/`) that walks through the setting, the results, the step
selection and the theory checks.

#### Inspect a problem:
`info` prints a problem's constants (L, α, the local condition number, the initial gap, ...)
and, for each method, the step size prescribed by the theory and its bound at each horizon. It
runs nothing.

```bash
vi_bench/run.sh info --problem logistic --batch 1 100 --horizons 100 10000
```

#### Rebuild a report:
`report` rewrites a finished run's `report.md` and figures without recomputing anything.

```bash
vi_bench/run.sh report results/logistic_stoch_full
```

#### Draw the paper's figures:
`paper` draws the paper's panels, in PDF and PNG, from finished runs: one panel for an
exact-gradient run and one per batch size for a batch run.

```bash
vi_bench/run.sh paper results/*_full --out results/paper_figures
```

## Layout:
```
rerun.sh               the experiment's steps
requirements.txt       Python packages
vi_bench/
  run.sh               wrapper of `python -m vi_bench` (one BLAS thread per process)
  __main__.py          command line (run, info, report, paper) and presets
  problems.py          the two problems: data, oracles, optimum, gap
  algorithms.py        BW-FISTA and FB-GVI, batched over runs
  weights.py           momentum weights
  linalg.py            proximal and JKO steps, KL and W2
  exact_quadratic.py   exact expectations on (a)
  theory.py            the guarantees and the theory steps
  rng.py               keyed noise streams
  protocol.py          tuning, evaluation, theory checks, cache
  blocks.py            tasks split into blocks (--split)
  report.py, plots.py  report.md and its figures
  paper_figures.py     the paper's panels
tests/                 the test suite
results/               the paper's runs and panels
```

## License:
MIT, see [LICENSE](LICENSE).

## References:


[1] M. Z. Diao, K. Balasubramanian, S. Chewi, and A. Salim, “Forward-backward Gaussian
variational inference via JKO in the Bures–Wasserstein space,” in International Conference on
Machine Learning, PMLR, 2023, pp. 7960–7991.

[2] A. Beck and M. Teboulle, “A fast iterative shrinkage-thresholding algorithm for linear
inverse problems,” SIAM Journal on Imaging Sciences, vol. 2, no. 1, pp. 183–202, 2009.

[3] A. Chambolle and T. Pock, “An introduction to continuous optimization for imaging,” Acta
Numerica, vol. 25, pp. 161–319, 2016.

## AI disclosure:

The code of this repository has been extended from a simple Jupyter Notebook prototype to this whole repository with the help of Claude Opus 5.5 by Anthropic. 
