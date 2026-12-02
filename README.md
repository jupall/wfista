# An Accelerated Proximal Gradient Method for Wasserstein Space

Code and results for the experiments of the paper: `BW-FISTA` against `FB-GVI` for Gaussian
variational inference.

---

## Introduction:
Gaussian variational inference (VI) approximates a target $\pi \propto \mathrm{exp}(-V)$ by the
Gaussian $\mu$ that minimizes $F(\mu) = \mathbb{E}_\mu[V] - \mathrm{Ent}(\mu)$, a composite
problem over the Bures–Wasserstein space [1]. Our work lifts this problem to the space of affine
transport maps, where accelerated proximal gradient methods [2, 3] apply. Our `W-FISTA` algorithm 
specialized to the Bures-Wasserstein space, `BW-FISTA`, handles the entropy with an exact proximal step, 
improving over the forward-backward method `FB-GVI` [1] both with deterministic and stochastic oracles.

This repository contains:
- `BW-FISTA` and `FB-GVI` for Gaussian VI, batched over runs, with exact or batch gradients;
- the paper's two experiments, with their tuning protocol and theory checks;
- the paper's runs and panels, rerun with one command.

## The paper's guarantees:
The code checks `BW-FISTA` against the paper's two theorems, called *Thm A* and *Thm B* here. They
hold for a potential $V$ that is $L$-smooth and $\ell$-strongly convex. Consider
$\mu_0 = \mathcal{N}(0, I)$, a minimizer $\mu^\star$, $R = W_2(\mu_0, \mu^\star)$ and $q = \ell h$,
then:

- **Thm A**, the deterministic `W-FISTA` guarantee: with exact gradients and a step
  $0 < h \le 1/L$, for every $k \ge 1$,

  $$F(\mu_k) - F(\mu^\star) \le \frac{8R^2}{h(k+1)^2} \mathrm{exp}\left(-\frac{k+1}{2}\sqrt{q}\right).$$

- **Thm B**, the stochastic W-FISTA guarantee: with an unbiased gradient oracle whose variance
  at $T$ is at most $\sigma^2 \zeta(T)^2$, and a step $0 < h \le 1/(2L)$ such that
  $h \le 1/(2\sigma k^{3/2})$, or $\ell > 0$ and $h \le \ell^3/(64\sigma^4)$, for every $k \ge 1$,

  $$\mathbb{E}[F(\mu_k) - F(\mu^\star)] \le \frac{8R^2}{h(k+1)^2} \mathrm{exp}\left(-\frac{k+1}{2}\sqrt{q}\right) + 2\bar{\sigma}^2 h \min\lbrace k, q^{-1/2} \rbrace,$$

  where $\bar{\sigma}^2 = 2\sigma^2 [(\zeta(T_0) + R)^2 + R^2]$, and
  $\min\lbrace k, q^{-1/2} \rbrace = k$ when $\ell = 0$. The first term is Thm A's accelerated
  rate; the second is due to the noise.

For Gaussian VI, the paper's oracle at $T(x) = b + Ax$ is
$\nabla V(T(\xi)) + \mathrm{sym}(\nabla^2 V(T(\xi)) A) x$, with $\xi \sim \mathcal{N}(0, I)$ and
$\mathrm{sym}(M) = (M + M^\top)/2$, for which $\sigma^2 = 2L^2$ and $\zeta(T) = \lVert A \rVert_F$.
The experiments average it over a batch of $m$ draws, so $\sigma^2 = 2L^2/m$, and start from
$\zeta(T_0) = \sqrt{d}$.

The *theory step* is the step the theorems prescribe at the horizon $K$. With exact gradients, it
is $h = 1/L$, since Thm A's bound decreases in $h$. With batch gradients, it is the step that
minimizes Thm B's bound at $k = K$ among those the theorem allows.

## The two experiments:
Both start from $\mu_0 = \mathcal{N}(0, I)$:
- **(a) Quadratic potential:** a Gaussian target in $d = 8$ with condition number
  $\kappa = L/\ell = 10^4$ ($L = 1$, $\ell = 10^{-4}$). Strongly convex, with every expectation in
  closed form.
- **(b) Bayesian logistic regression with a flat prior:** the data of [1] ($d = 10$, $n = 20$),
  the last feature drawn with standard deviation $0.0281$, so that the condition number at the
  optimum is $\approx 10^4$ ($L = 1/4$). Convex only ($\ell = 0$); a linear program certifies
  that the data are not linearly separable, so $\mu^\star$ exists.


Each method runs with the exact gradient oracle and with batch oracles averaging
$m = 1, 10, 100$ or $1000$ samples. For each $m$ and each of 15 horizons $K$ from $10$ to $10^5$,
a run is a fresh $K$-iteration run from $\mu_0$, and only its last iterate counts. The step size
is tuned on a log grid, by the mean last-iterate gap over 8 seeds; the tuned step and the theory
step are then evaluated on 16 held-out seeds and checked against every guarantee whose conditions
they meet: Thm A or Thm B for `BW-FISTA`, and those of [1] for `FB-GVI`. On the quadratic, the
BW-FISTA checks also bound the squared distance $\lVert T_K - T^\star \rVert^2$ by $2/\ell$ times
the bound on the gap, which follows from strong convexity.

| | Exact gradients | Batch, $m = 1$ | Batch, $m = 100$ |
|:-:|:-:|:-:|:-:|
| (a) | ![(a), exact gradients](results/paper_figures/quadratic_deterministic_last_only.png) | ![(a), m = 1](results/paper_figures/quadratic_stochastic_last_m1.png) | ![(a), m = 100](results/paper_figures/quadratic_stochastic_last_m100.png) |
| (b) | ![(b), exact gradients](results/paper_figures/logistic_deterministic_last_only.png) | ![(b), m = 1](results/paper_figures/logistic_stochastic_last_m1.png) | ![(b), m = 100](results/paper_figures/logistic_stochastic_last_m100.png) |


## How to rerun the experiments:
```bash
pip install -r requirements.txt   # Python >= 3.10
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
| `--oracle det` or `stoch` | uses exact gradients, or batch gradients averaging $m$ samples |
| `--preset smoke`, `quick` or `full` | sets the size of the run (see below) |
| `--batch 1 10 100` | sets the batch sizes $m$ (with `--oracle stoch`) |
| `--horizons 10 100 1000` | sets the iteration budgets $K$, each one a fresh run |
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
`info` prints a problem's constants ($L$, $\alpha$, the local condition number, the initial gap,
...) and, for each method, the step size prescribed by the theory and its bound at each horizon.
It runs nothing.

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
