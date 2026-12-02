# vi_bench — quadratic, stochastic oracle

Preset `full`, config digest `bf3904405b30`, constants `manuscript`, master seed 0. Run 2026-11-29 19:11:35 → 2026-11-29 19:21:41 (606 s). Command: `python -m vi_bench run --preset full --jobs 16 --split --problem quadratic --oracle stoch --out results_new_theorems/quadratic_stoch_full`. Report built 2026-11-29 19:21:47. Raw rows: `tuning.csv`, `selection.csv`, `eval.csv`, `summary.csv`, `checks.csv`; constants and theory steps: `problem.json`.

## 1. Setting

**(a) Strongly convex case: quadratic potential.** $V(x)=\tfrac12(x-c)^\top Q(x-c)$ on $\mathbb R^{8}$. The eigenvalues of $Q$ are geometrically spaced in $[\alpha, L] = [1.00e-04, 1]$ ($\kappa = 1.00e+04$; normalization `fixed_L` (the paper's): $L = 1$, so a large $\kappa$ shows up as a wide target, $\mathrm{spec}(\Sigma^\star) = [1, \kappa]$) in a random orthonormal basis (seed 0), and $c = 0.3\cdot\mathbf 1$. The target $\pi \propto e^{-V}$ is Gaussian, so $\mu^\star = \pi = N(c, Q^{-1})$. Every expectation is in closed form: the theory checks compare each guarantee with the **exact** expectation of the measured quantity (per-eigendirection recursions of the first two moments), not with a Monte Carlo estimate.

$\mathcal F(\mu) = \mathbb E_\mu[V] - \mathrm{Ent}(\mu)$ over Gaussians $\mu = N(b, AA^\top)$, $\mu_0 = N(0, 1^2 I)$.

| quantity | value |
|---|---|
| dimension $d$ | 8 |
| smoothness $L$ | 1 |
| strong convexity $\alpha$ | 1.00e-04 |
| $\kappa = L/\alpha$ | 1.00e+04 |
| $R^2 = \|T_0 - T^\star\|^2 = W_2^2(\mu_0,\mu^\star)$ | 1.33e+04 |
| $\mathrm{tr}\,\Sigma^\star$ | 1.37e+04 |
| $\lambda_{\max}(\Sigma^\star)$, $\lambda_{\min}(\Sigma^\star)$ | 1e+04, 1 |
| $\zeta(T_0) = \|A_0\|_F$ | 2.83 |
| $\mathcal F(\mu_0) - \mathcal F^\star$ | 15.1 |

**Oracle.** Hessian Monte Carlo with batch $m$: $\hat p = \frac1m\sum_j \nabla V(X_j)$, $\hat M = \frac1m\sum_j\nabla^2 V(X_j)$, $X_j = b + A\xi_j$, $\xi_j\sim N(0,I)$ i.i.d.; both methods receive the same oracle at the point where they query it, and the same draws $\xi$ (common random numbers). Constants of the stochastic oracle, variance $\le \sigma^2\zeta(T)^2$ (manuscript constants: $\sigma^2 = 2L^2/m$, $\zeta(T) = \|A\|_F$):

| m | σ² | σ̄² = 2σ²[(ζ(T₀) + R)² + R²] |
|---|---|---|
| 1 | 2 | 1.09e+05 |
| 10 | 0.2 | 1.09e+04 |
| 100 | 0.02 | 1.09e+03 |
| 1000 | 2.00e-03 | 109 |

## 2. Methods

* **BW-FISTA** (W-FISTA on the Bures–Wasserstein lift): forward step on the potential energy at the extrapolated point, backward (proximal) step on the negative entropy, extrapolation with the Chambolle–Pock weights that cover the convex and the strongly convex case at once: $q = \alpha h$ with $\alpha = 1.00e-04$ (the problem's modulus), $t_0 = 0$, $t_{k+1} = \tfrac12\big(1 - q t_k^2 + \sqrt{(1 - q t_k^2)^2 + 4t_k^2}\big)$, $\beta_k = \frac{t_k - 1}{t_{k+1}}\cdot\frac{1 - q t_{k+1}}{1 - q}$. For $q = 0$ these are Beck–Teboulle's weights.
* **FB-GVI** (Diao, Balasubramanian, Chewi & Salim, ICML 2023): the same forward step at the current iterate followed by the JKO step of the entropy, no momentum.

## 3. Protocol (fresh runs, last iterate)

* Horizons $K \in \{10, 19, 37, 72, 139, 268, 518, 1000, 1930, 3730, 7247, 13803, 26709, 51680, 100000\}$, batch sizes $m \in \{1, 10, 100, 1000\}$. **Every reported number comes from a fresh run of exactly $K$ iterations started at $\mu_0$**; no horizon reuses the prefix of a longer run, and only the last iterate $\mu_K$ is reported (the guarantees are last-iterate guarantees; the one exception, Diao et al.'s best-iterate Thm 5.7, is labelled).
* **Tuned step.** Grid $hL \in [1.00e-08, 1]$, 65 log-spaced values. Each value is run on 8 tuning seeds; the step with the smallest **mean** last-iterate gap is selected (a diverged run counts as $+\infty$).
* **Theory step.** BW-FISTA: Thm A ($h = 1/L$) with the exact oracle, otherwise the minimiser of Thm B's bound at horizon $K$ over its admissible steps. FB-GVI: $\eta = 1/L$ with the exact oracle (Diao Thm 5.2/5.4), otherwise the minimiser of Diao Thm 5.7 (convex; best iterate) or 5.8 (strongly convex) in the form their proofs establish, with the batch-$m$ variance (our extension).
* **Held-out evaluation.** Both steps are rerun on 16 fresh seeds whose noise streams are disjoint from tuning (and shared by both methods and regimes); reported are means, medians and interquartile ranges over these seeds.
* **Theory checks.** Every guarantee whose step conditions hold at the evaluated $(K, h)$ is compared with the measured quantity: exact expectations on the quadratic, deterministic values with the exact oracle, otherwise the Monte Carlo mean (`pass` if mean ≤ bound, `inconclusive` if only mean − 3 se ≤ bound, `VIOLATION` otherwise). Diao et al.'s best-iterate bound is compared with the minimum over 40 log-spaced iterations, which is at least the minimum over all iterations, so a pass is conclusive.

## 4. Results

Simulated gaps are means ± one standard error over the held-out seeds (median in brackets). `†` marks a value below 1.00e-20, i.e. float64 rounding noise (long runs plateau at 1e-29..1e-25). `E gap` is the exact expectation from the closed-form recursion (no Monte Carlo error and no float floor), and `BW/FB` is its ratio (< 1: BW-FISTA better). `paired` is the geometric-mean ratio over the shared held-out seeds, $10^{\bar d}$ with $d = \log_{10}(\text{gap}_{BW}/\text{gap}_{FB})$ (seeds where both are below the resolution are ties and dropped), and `*` marks $|\bar d| > 2\,\mathrm{se}$.

### 4.1 Tuned step

| m | K | BW-FISTA $hL$ | BW-FISTA gap | BW-FISTA E gap | FB-GVI $hL$ | FB-GVI gap | FB-GVI E gap | BW/FB | paired |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 1 (grid max) | 5.8 ± 0.13 [5.6] | 5.88 | 1 (grid max) | 7.39 ± 0.14 [7.18] | 7.45 | 0.7892 | 0.7839* |
| 1 | 19 | 1 (grid max) | 3.82 ± 0.14 [3.59] | 3.95 | 1 (grid max) | 6.01 ± 0.13 [5.83] | 6.1 | 0.6468 | 0.6318* |
| 1 | 37 | 0.75 | 2.48 ± 0.12 [2.49] | 2.56 | 1 (grid max) | 4.75 ± 0.16 [4.55] | 4.86 | 0.5265 | 0.5162* |
| 1 | 72 | 0.75 | 1.51 ± 0.13 [1.6] | 1.52 | 1 (grid max) | 3.58 ± 0.089 [3.4] | 3.78 | 0.4025 | 0.3994* |
| 1 | 139 | 0.422 | 0.996 ± 0.12 [0.851] | 1.06 | 1 (grid max) | 2.82 ± 0.16 [2.57] | 2.88 | 0.369 | 0.3294* |
| 1 | 268 | 0.422 | 0.683 ± 0.082 [0.618] | 0.835 | 0.75 | 2.19 ± 0.099 [2.02] | 2.21 | 0.3773 | 0.2826* |
| 1 | 518 | 0.1 | 0.605 ± 0.1 [0.5] | 0.666 | 1 (grid max) | 1.54 ± 0.14 [1.37] | 1.56 | 0.4273 | 0.3524* |
| 1 | 1000 | 0.0562 | 0.651 ± 0.11 [0.588] | 0.588 | 0.75 | 1.14 ± 0.094 [1.04] | 1.07 | 0.5479 | 0.4565* |
| 1 | 1930 | 0.0133 | 0.579 ± 0.13 [0.51] | 0.455 | 0.75 | 0.618 ± 0.057 [0.573] | 0.729 | 0.6239 | 0.6568 |
| 1 | 3730 | 0.00316 | 0.277 ± 0.068 [0.173] | 0.335 | 0.422 | 0.459 ± 0.029 [0.43] | 0.494 | 0.6783 | 0.45* |
| 1 | 7247 | 0.000422 | 0.305 ± 0.057 [0.264] | 0.242 | 0.422 | 0.325 ± 0.079 [0.202] | 0.297 | 0.8161 | 0.997 |
| 1 | 13803 | 0.000178 | 0.13 ± 0.017 [0.117] | 0.159 | 0.237 | 0.203 ± 0.017 [0.199] | 0.198 | 0.8013 | 0.5872* |
| 1 | 26709 | 5.62e-05 | 0.109 ± 0.024 [0.077] | 0.102 | 0.237 | 0.0738 ± 0.011 [0.0668] | 0.114 | 0.8978 | 1.333 |
| 1 | 51680 | 2.37e-05 | 0.0446 ± 0.01 [0.036] | 0.0643 | 0.133 | 0.0676 ± 0.013 [0.0408] | 0.0673 | 0.9549 | 0.6029* |
| 1 | 100000 | 1.78e-05 | 0.0444 ± 6.8e-03 [0.0446] | 0.0608 | 0.075 | 0.052 ± 0.011 [0.033] | 0.0411 | 1.479 | 0.8226 |
| 10 | 10 | 1 (grid max) | 5.27 ± 0.031 [5.22] | 5.26 | 1 (grid max) | 6.94 ± 0.03 [6.89] | 6.92 | 0.7592 | 0.7592* |
| 10 | 19 | 1 (grid max) | 3.24 ± 0.014 [3.23] | 3.24 | 1 (grid max) | 5.57 ± 0.016 [5.55] | 5.57 | 0.5819 | 0.5821* |
| 10 | 37 | 1 (grid max) | 1.67 ± 0.02 [1.66] | 1.66 | 1 (grid max) | 4.33 ± 0.018 [4.31] | 4.32 | 0.3838 | 0.3847* |
| 10 | 72 | 1 (grid max) | 0.61 ± 8.9e-03 [0.596] | 0.66 | 1 (grid max) | 3.2 ± 5.0e-03 [3.19] | 3.24 | 0.204 | 0.1906* |
| 10 | 139 | 1 (grid max) | 0.251 ± 0.037 [0.197] | 0.211 | 1 (grid max) | 2.38 ± 0.034 [2.31] | 2.33 | 0.0905 | 0.09387* |
| 10 | 268 | 0.75 | 0.096 ± 0.015 [0.0713] | 0.101 | 1 (grid max) | 1.61 ± 0.014 [1.61] | 1.6 | 0.06325 | 0.04947* |
| 10 | 518 | 0.237 | 0.085 ± 0.014 [0.0605] | 0.0765 | 1 (grid max) | 0.997 ± 9.4e-03 [0.988] | 1.02 | 0.07521 | 0.07074* |
| 10 | 1000 | 0.0422 | 0.08 ± 0.012 [0.0672] | 0.0717 | 1 (grid max) | 0.588 ± 0.025 [0.554] | 0.591 | 0.1213 | 0.1146* |
| 10 | 1930 | 0.1 | 0.0713 ± 0.015 [0.0563] | 0.0666 | 1 (grid max) | 0.306 ± 0.012 [0.3] | 0.307 | 0.2172 | 0.1729* |
| 10 | 3730 | 0.0133 | 0.0469 ± 8.2e-03 [0.0426] | 0.0473 | 1 (grid max) | 0.152 ± 0.016 [0.126] | 0.146 | 0.3248 | 0.2445* |
| 10 | 7247 | 0.00133 | 0.032 ± 6.7e-03 [0.0213] | 0.0282 | 0.75 | 0.0751 ± 8.6e-03 [0.0657] | 0.0746 | 0.3775 | 0.3237* |
| 10 | 13803 | 0.000422 | 0.0224 ± 4.8e-03 [0.0142] | 0.0198 | 0.562 | 0.042 ± 6.9e-03 [0.0294] | 0.0381 | 0.5189 | 0.4435* |
| 10 | 26709 | 0.0001 | 0.0133 ± 2.4e-03 [8.39e-03] | 0.0126 | 0.422 | 0.0152 ± 2.7e-03 [0.0122] | 0.0204 | 0.619 | 0.8283 |
| 10 | 51680 | 5.62e-05 | 0.0148 ± 5.4e-03 [8.40e-03] | 9.88e-03 | 0.237 | 0.0165 ± 3.7e-03 [0.0117] | 0.0109 | 0.9042 | 0.7252 |
| 10 | 100000 | 7.5e-06 | 3.71e-03 ± 6.3e-04 [2.69e-03] | 4.66e-03 | 0.133 | 4.82e-03 ± 9.9e-04 [3.91e-03] | 6.08e-03 | 0.7673 | 0.7702 |
| 100 | 10 | 1 (grid max) | 5.2 ± 2.0e-03 [5.19] | 5.19 | 1 (grid max) | 6.87 ± 1.9e-03 [6.87] | 6.87 | 0.7559 | 0.7561* |
| 100 | 19 | 1 (grid max) | 3.17 ± 2.9e-03 [3.17] | 3.17 | 1 (grid max) | 5.52 ± 3.0e-03 [5.52] | 5.52 | 0.5747 | 0.575* |
| 100 | 37 | 1 (grid max) | 1.58 ± 1.9e-03 [1.57] | 1.58 | 1 (grid max) | 4.26 ± 1.2e-03 [4.26] | 4.26 | 0.3699 | 0.3699* |
| 100 | 72 | 1 (grid max) | 0.572 ± 2.3e-03 [0.571] | 0.571 | 1 (grid max) | 3.18 ± 2.1e-03 [3.18] | 3.18 | 0.1794 | 0.1797* |
| 100 | 139 | 1 (grid max) | 0.117 ± 2.5e-03 [0.114] | 0.114 | 1 (grid max) | 2.28 ± 2.1e-03 [2.28] | 2.28 | 0.04986 | 0.05091* |
| 100 | 268 | 1 (grid max) | 0.0154 ± 4.2e-03 [8.70e-03] | 0.0124 | 1 (grid max) | 1.55 ± 4.1e-03 [1.54] | 1.54 | 8.055e-03 | 7.029e-03* |
| 100 | 518 | 0.316 | 8.50e-03 ± 1.2e-03 [7.10e-03] | 8.19e-03 | 1 (grid max) | 0.965 ± 3.3e-03 [0.959] | 0.962 | 8.512e-03 | 7.050e-03* |
| 100 | 1000 | 0.178 | 7.12e-03 ± 1.6e-03 [4.48e-03] | 7.40e-03 | 1 (grid max) | 0.535 ± 1.3e-03 [0.533] | 0.537 | 0.01378 | 9.121e-03* |
| 100 | 1930 | 0.0237 | 6.18e-03 ± 1.2e-03 [3.90e-03] | 5.41e-03 | 1 (grid max) | 0.253 ± 1.9e-03 [0.251] | 0.253 | 0.02142 | 0.01759* |
| 100 | 3730 | 0.0075 | 3.56e-03 ± 7.5e-04 [2.96e-03] | 4.27e-03 | 1 (grid max) | 0.0918 ± 1.5e-03 [0.0898] | 0.0914 | 0.04674 | 0.02741* |
| 100 | 7247 | 0.00237 | 2.69e-03 ± 3.9e-04 [2.51e-03] | 3.34e-03 | 1 (grid max) | 0.0245 ± 2.3e-03 [0.0205] | 0.0224 | 0.1487 | 0.09831* |
| 100 | 13803 | 0.001 | 3.55e-03 ± 9.4e-04 [2.45e-03] | 2.74e-03 | 1 (grid max) | 8.28e-03 ± 1.4e-03 [8.22e-03] | 7.07e-03 | 0.3872 | 0.3917* |
| 100 | 26709 | 0.001 | 2.65e-03 ± 4.7e-04 [2.22e-03] | 2.63e-03 | 0.562 | 2.54e-03 ± 5.3e-04 [1.70e-03] | 3.14e-03 | 0.8389 | 0.9533 |
| 100 | 51680 | 5.62e-05 | 8.43e-04 ± 1.4e-04 [5.59e-04] | 1.13e-03 | 0.422 | 1.74e-03 ± 5.0e-04 [9.18e-04] | 1.78e-03 | 0.6334 | 0.6651 |
| 100 | 100000 | 1.33e-05 | 6.04e-04 ± 7.5e-05 [5.56e-04] | 6.51e-04 | 0.178 | 9.45e-04 ± 2.1e-04 [5.88e-04] | 8.62e-04 | 0.755 | 0.7391 |
| 1000 | 10 | 1 (grid max) | 5.19 ± 2.4e-04 [5.19] | 5.19 | 1 (grid max) | 6.87 ± 2.5e-04 [6.86] | 6.87 | 0.7556 | 0.7556* |
| 1000 | 19 | 1 (grid max) | 3.16 ± 1.2e-04 [3.16] | 3.16 | 1 (grid max) | 5.51 ± 9.7e-05 [5.51] | 5.51 | 0.574 | 0.574* |
| 1000 | 37 | 1 (grid max) | 1.57 ± 1.7e-04 [1.57] | 1.57 | 1 (grid max) | 4.26 ± 1.6e-04 [4.26] | 4.26 | 0.3685 | 0.3685* |
| 1000 | 72 | 1 (grid max) | 0.562 ± 1.9e-04 [0.562] | 0.562 | 1 (grid max) | 3.18 ± 1.6e-04 [3.18] | 3.18 | 0.1769 | 0.1769* |
| 1000 | 139 | 1 (grid max) | 0.104 ± 2.0e-04 [0.104] | 0.104 | 1 (grid max) | 2.27 ± 1.6e-04 [2.27] | 2.27 | 0.04569 | 0.04574* |
| 1000 | 268 | 1 (grid max) | 2.10e-03 ± 2.0e-04 [1.80e-03] | 2.16e-03 | 1 (grid max) | 1.54 ± 1.7e-04 [1.54] | 1.54 | 1.403e-03 | 1.290e-03* |
| 1000 | 518 | 0.422 | 1.06e-03 ± 1.4e-04 [1.05e-03] | 9.37e-04 | 1 (grid max) | 0.957 ± 1.8e-04 [0.956] | 0.957 | 9.796e-04 | 9.517e-04* |
| 1000 | 1000 | 0.1 | 8.19e-04 ± 1.3e-04 [7.55e-04] | 7.90e-04 | 1 (grid max) | 0.531 ± 2.4e-04 [0.531] | 0.531 | 1.486e-03 | 1.195e-03* |
| 1000 | 1930 | 0.075 | 5.09e-04 ± 1.0e-04 [4.26e-04] | 6.53e-04 | 1 (grid max) | 0.247 ± 1.8e-04 [0.247] | 0.247 | 2.644e-03 | 1.414e-03* |
| 1000 | 3730 | 0.01 | 6.38e-04 ± 1.1e-04 [4.92e-04] | 5.79e-04 | 1 (grid max) | 0.0859 ± 1.4e-04 [0.0856] | 0.086 | 6.732e-03 | 6.120e-03* |
| 1000 | 7247 | 0.00562 | 5.04e-04 ± 1.1e-04 [3.42e-04] | 4.10e-04 | 1 (grid max) | 0.0172 ± 2.6e-04 [0.0168] | 0.017 | 0.02412 | 0.02022* |
| 1000 | 13803 | 0.00178 | 2.89e-04 ± 7.4e-05 [2.09e-04] | 3.08e-04 | 1 (grid max) | 1.60e-03 ± 1.4e-04 [1.35e-03] | 1.65e-03 | 0.1872 | 0.1059* |
| 1000 | 26709 | 0.000422 | 2.21e-04 ± 4.9e-05 [1.52e-04] | 2.14e-04 | 1 (grid max) | 4.95e-04 ± 1.0e-04 [3.94e-04] | 6.09e-04 | 0.3509 | 0.4769 |
| 1000 | 51680 | 0.0001 | 1.56e-04 ± 3.0e-05 [1.30e-04] | 1.49e-04 | 0.422 | 1.98e-04 ± 3.7e-05 [1.62e-04] | 2.15e-04 | 0.6911 | 0.7907 |
| 1000 | 100000 | 3.16e-05 | 6.73e-05 ± 1.4e-05 [5.23e-05] | 8.48e-05 | 0.237 | 1.29e-04 ± 3.2e-05 [1.09e-04] | 1.09e-04 | 0.7807 | 0.5296 |

### 4.1b Noise-free tuning (quadratic)

The smallest **expected** last-iterate gap over the same step grid (exact recursion) and the step that attains it: the comparison of the methods with the tuning noise removed. `tuned / best` is the expected gap at the step selected on the tuning seeds divided by this optimum (1 = the seeds found the best grid step).

| m | K | BW-FISTA best $hL$ | BW-FISTA best E gap | BW-FISTA tuned / best | FB-GVI best $hL$ | FB-GVI best E gap | FB-GVI tuned / best | BW/FB (best) |
|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 1 | 5.88 | 1 | 1 | 7.45 | 1 | 0.7892 |
| 1 | 19 | 1 | 3.95 | 1 | 1 | 6.1 | 1 | 0.6468 |
| 1 | 37 | 1 | 2.46 | 1.04 | 1 | 4.86 | 1 | 0.5058 |
| 1 | 72 | 0.75 | 1.52 | 1 | 1 | 3.78 | 1 | 0.4025 |
| 1 | 139 | 0.562 | 1.03 | 1.03 | 1 | 2.88 | 1 | 0.3578 |
| 1 | 268 | 0.237 | 0.808 | 1.03 | 1 | 2.14 | 1.03 | 0.3776 |
| 1 | 518 | 0.075 | 0.663 | 1 | 1 | 1.56 | 1 | 0.4253 |
| 1 | 1000 | 0.0237 | 0.539 | 1.09 | 0.75 | 1.07 | 1 | 0.5022 |
| 1 | 1930 | 0.0075 | 0.426 | 1.07 | 0.75 | 0.729 | 1 | 0.5842 |
| 1 | 3730 | 0.00178 | 0.323 | 1.04 | 0.562 | 0.47 | 1.05 | 0.6869 |
| 1 | 7247 | 0.000562 | 0.231 | 1.05 | 0.422 | 0.297 | 1 | 0.779 |
| 1 | 13803 | 0.000178 | 0.159 | 1 | 0.316 | 0.186 | 1.07 | 0.8553 |
| 1 | 26709 | 5.62e-05 | 0.102 | 1 | 0.237 | 0.114 | 1 | 0.8978 |
| 1 | 51680 | 1.78e-05 | 0.0627 | 1.03 | 0.133 | 0.0673 | 1 | 0.9311 |
| 1 | 100000 | 5.62e-06 | 0.0365 | 1.66 | 0.1 | 0.0406 | 1.01 | 0.8988 |
| 10 | 10 | 1 | 5.26 | 1 | 1 | 6.92 | 1 | 0.7592 |
| 10 | 19 | 1 | 3.24 | 1 | 1 | 5.57 | 1 | 0.5819 |
| 10 | 37 | 1 | 1.66 | 1 | 1 | 4.32 | 1 | 0.3838 |
| 10 | 72 | 1 | 0.66 | 1 | 1 | 3.24 | 1 | 0.204 |
| 10 | 139 | 1 | 0.211 | 1 | 1 | 2.33 | 1 | 0.0905 |
| 10 | 268 | 0.75 | 0.101 | 1 | 1 | 1.6 | 1 | 0.06325 |
| 10 | 518 | 0.237 | 0.0765 | 1 | 1 | 1.02 | 1 | 0.07521 |
| 10 | 1000 | 0.075 | 0.0628 | 1.14 | 1 | 0.591 | 1 | 0.1063 |
| 10 | 1930 | 0.0178 | 0.05 | 1.33 | 1 | 0.307 | 1 | 0.1629 |
| 10 | 3730 | 0.00562 | 0.0391 | 1.21 | 1 | 0.146 | 1 | 0.2683 |
| 10 | 7247 | 0.00133 | 0.0282 | 1 | 0.75 | 0.0746 | 1 | 0.3775 |
| 10 | 13803 | 0.000422 | 0.0198 | 1 | 0.562 | 0.0381 | 1 | 0.5189 |
| 10 | 26709 | 0.0001 | 0.0126 | 1 | 0.422 | 0.0204 | 1 | 0.619 |
| 10 | 51680 | 3.16e-05 | 7.67e-03 | 1.29 | 0.237 | 0.0109 | 1 | 0.7022 |
| 10 | 100000 | 1e-05 | 4.63e-03 | 1.01 | 0.133 | 6.08e-03 | 1 | 0.7619 |
| 100 | 10 | 1 | 5.19 | 1 | 1 | 6.87 | 1 | 0.7559 |
| 100 | 19 | 1 | 3.17 | 1 | 1 | 5.52 | 1 | 0.5747 |
| 100 | 37 | 1 | 1.58 | 1 | 1 | 4.26 | 1 | 0.3699 |
| 100 | 72 | 1 | 0.571 | 1 | 1 | 3.18 | 1 | 0.1794 |
| 100 | 139 | 1 | 0.114 | 1 | 1 | 2.28 | 1 | 0.04986 |
| 100 | 268 | 1 | 0.0124 | 1 | 1 | 1.54 | 1 | 8.055e-03 |
| 100 | 518 | 0.316 | 8.19e-03 | 1 | 1 | 0.962 | 1 | 8.512e-03 |
| 100 | 1000 | 0.1 | 6.69e-03 | 1.11 | 1 | 0.537 | 1 | 0.01246 |
| 100 | 1930 | 0.0237 | 5.41e-03 | 1 | 1 | 0.253 | 1 | 0.02142 |
| 100 | 3730 | 0.0075 | 4.27e-03 | 1 | 1 | 0.0914 | 1 | 0.04674 |
| 100 | 7247 | 0.00178 | 3.15e-03 | 1.06 | 1 | 0.0224 | 1 | 0.1404 |
| 100 | 13803 | 0.000562 | 2.28e-03 | 1.2 | 1 | 7.07e-03 | 1 | 0.3222 |
| 100 | 26709 | 0.000133 | 1.49e-03 | 1.77 | 0.562 | 3.14e-03 | 1 | 0.4745 |
| 100 | 51680 | 4.22e-05 | 9.66e-04 | 1.17 | 0.316 | 1.61e-03 | 1.11 | 0.5997 |
| 100 | 100000 | 1e-05 | 5.94e-04 | 1.1 | 0.178 | 8.62e-04 | 1 | 0.6894 |
| 1000 | 10 | 1 | 5.19 | 1 | 1 | 6.87 | 1 | 0.7556 |
| 1000 | 19 | 1 | 3.16 | 1 | 1 | 5.51 | 1 | 0.574 |
| 1000 | 37 | 1 | 1.57 | 1 | 1 | 4.26 | 1 | 0.3685 |
| 1000 | 72 | 1 | 0.562 | 1 | 1 | 3.18 | 1 | 0.1769 |
| 1000 | 139 | 1 | 0.104 | 1 | 1 | 2.27 | 1 | 0.04569 |
| 1000 | 268 | 1 | 2.16e-03 | 1 | 1 | 1.54 | 1 | 1.403e-03 |
| 1000 | 518 | 0.422 | 9.37e-04 | 1 | 1 | 0.957 | 1 | 9.796e-04 |
| 1000 | 1000 | 0.1 | 7.90e-04 | 1 | 1 | 0.531 | 1 | 1.486e-03 |
| 1000 | 1930 | 0.075 | 6.53e-04 | 1 | 1 | 0.247 | 1 | 2.644e-03 |
| 1000 | 3730 | 0.0237 | 5.30e-04 | 1.09 | 1 | 0.086 | 1 | 6.163e-03 |
| 1000 | 7247 | 0.00562 | 4.10e-04 | 1 | 1 | 0.017 | 1 | 0.02412 |
| 1000 | 13803 | 0.00178 | 3.08e-04 | 1 | 1 | 1.65e-03 | 1 | 0.1872 |
| 1000 | 26709 | 0.000422 | 2.14e-04 | 1 | 0.75 | 4.59e-04 | 1.33 | 0.4655 |
| 1000 | 51680 | 0.000133 | 1.39e-04 | 1.07 | 0.422 | 2.15e-04 | 1 | 0.6476 |
| 1000 | 100000 | 3.16e-05 | 8.48e-05 | 1 | 0.237 | 1.09e-04 | 1 | 0.7807 |

### 4.2 Theory step

| m | K | BW-FISTA $hL$ | BW-FISTA gap | BW-FISTA E gap | FB-GVI $hL$ | FB-GVI gap | FB-GVI E gap | BW/FB | paired | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 0.0112 | 14 ± 1.4e-03 [14] | 14 | 2.08e-10 | 15.1 ± 1.2e-11 [15.1] | 15.1 | 0.923 | 0.923* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 19 | 0.00427 | 13.8 ± 7.0e-04 [13.8] | 13.8 | 2.08e-10 | 15.1 ± 1.4e-11 [15.1] | 15.1 | 0.9126 | 0.9126* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 37 | 0.00157 | 13.5 ± 6.1e-04 [13.5] | 13.5 | 2.08e-10 | 15.1 ± 1.7e-11 [15.1] | 15.1 | 0.8952 | 0.8952* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 72 | 0.000579 | 13.2 ± 6.9e-04 [13.2] | 13.2 | 2.08e-10 | 15.1 ± 2.5e-11 [15.1] | 15.1 | 0.8709 | 0.8709* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 139 | 0.000216 | 12.7 ± 6.1e-04 [12.7] | 12.7 | 2.08e-10 | 15.1 ± 4.8e-11 [15.1] | 15.1 | 0.8401 | 0.8401* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 268 | 8.06e-05 | 12.1 ± 2.9e-04 [12.1] | 12.1 | 2.08e-10 | 15.1 ± 6.7e-11 [15.1] | 15.1 | 0.8029 | 0.8029* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 518 | 3e-05 | 11.5 ± 3.3e-04 [11.5] | 11.5 | 2.08e-10 | 15.1 ± 9.3e-11 [15.1] | 15.1 | 0.7598 | 0.7598* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 1000 | 1.12e-05 | 10.8 ± 3.1e-04 [10.8] | 10.8 | 2.08e-10 | 15.1 ± 1.1e-10 [15.1] | 15.1 | 0.7124 | 0.7124* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 1930 | 4.17e-06 | 10 ± 2.0e-04 [10] | 10 | 2.08e-10 | 15.1 ± 1.8e-10 [15.1] | 15.1 | 0.662 | 0.662* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 3730 | 1.55e-06 | 9.22 ± 1.5e-04 [9.22] | 9.22 | 2.08e-10 | 15.1 ± 2.5e-10 [15.1] | 15.1 | 0.61 | 0.61* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 7247 | 5.73e-07 | 8.43 ± 1.2e-04 [8.43] | 8.43 | 2.08e-10 | 15.1 ± 4.0e-10 [15.1] | 15.1 | 0.5574 | 0.5574* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 13803 | 2.18e-07 | 7.67 ± 5.3e-05 [7.67] | 7.67 | 2.08e-10 | 15.1 ± 3.2e-10 [15.1] | 15.1 | 0.5072 | 0.5072* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 26709 | 8.1e-08 | 6.91 ± 8.3e-05 [6.91] | 6.91 | 2.08e-10 | 15.1 ± 6.7e-10 [15.1] | 15.1 | 0.4571 | 0.4571* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 51680 | 3.01e-08 | 6.19 ± 4.0e-05 [6.19] | 6.19 | 2.08e-10 | 15.1 ± 8.4e-10 [15.1] | 15.1 | 0.4094 | 0.4094* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1 | 100000 | 1.12e-08 | 5.51 ± 3.9e-05 [5.51] | 5.51 | 2.08e-10 | 15.1 ± 1.3e-09 [15.1] | 15.1 | 0.3643 | 0.3643* |  |
| 10 | 10 | 0.0354 | 12.4 ± 4.8e-04 [12.4] | 12.4 | 2.08e-09 | 15.1 ± 3.7e-11 [15.1] | 15.1 | 0.8172 | 0.8171* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 19 | 0.0135 | 12 ± 5.0e-04 [12] | 12 | 2.08e-09 | 15.1 ± 3.8e-11 [15.1] | 15.1 | 0.7966 | 0.7966* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 37 | 0.00497 | 11.6 ± 3.1e-04 [11.6] | 11.6 | 2.08e-09 | 15.1 ± 5.8e-11 [15.1] | 15.1 | 0.7654 | 0.7654* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 72 | 0.00183 | 11 ± 2.4e-04 [11] | 11 | 2.08e-09 | 15.1 ± 7.8e-11 [15.1] | 15.1 | 0.7261 | 0.7261* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 139 | 0.000682 | 10.3 ± 4.0e-04 [10.3] | 10.3 | 2.08e-09 | 15.1 ± 1.8e-10 [15.1] | 15.1 | 0.6812 | 0.6812* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 268 | 0.000255 | 9.56 ± 1.6e-04 [9.56] | 9.56 | 2.08e-09 | 15.1 ± 1.1e-10 [15.1] | 15.1 | 0.6326 | 0.6326* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 518 | 9.48e-05 | 8.8 ± 2.0e-04 [8.8] | 8.8 | 2.08e-09 | 15.1 ± 2.3e-10 [15.1] | 15.1 | 0.582 | 0.582* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 1000 | 3.54e-05 | 8.03 ± 1.3e-04 [8.03] | 8.03 | 2.08e-09 | 15.1 ± 3.8e-10 [15.1] | 15.1 | 0.5311 | 0.5311* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 1930 | 1.32e-05 | 7.27 ± 3.0e-05 [7.27] | 7.27 | 2.08e-09 | 15.1 ± 5.8e-10 [15.1] | 15.1 | 0.4809 | 0.4809* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 3730 | 4.91e-06 | 6.54 ± 5.1e-05 [6.54] | 6.54 | 2.08e-09 | 15.1 ± 6.6e-10 [15.1] | 15.1 | 0.4323 | 0.4323* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 7247 | 1.81e-06 | 5.83 ± 3.9e-05 [5.83] | 5.83 | 2.08e-09 | 15.1 ± 1.4e-09 [15.1] | 15.1 | 0.3858 | 0.3858* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 10 | 13803 | 6.89e-07 | 5.19 ± 2.4e-05 [5.19] | 5.19 | 2.08e-09 | 15.1 ± 1.5e-09 [15.1] | 15.1 | 0.3431 | 0.3431* |  |
| 10 | 26709 | 2.56e-07 | 4.56 ± 1.3e-05 [4.56] | 4.56 | 2.08e-09 | 15.1 ± 1.8e-09 [15.1] | 15.1 | 0.3017 | 0.3017* |  |
| 10 | 51680 | 9.52e-08 | 3.98 ± 1.3e-05 [3.98] | 3.98 | 2.08e-09 | 15.1 ± 2.4e-09 [15.1] | 15.1 | 0.2631 | 0.2631* |  |
| 10 | 100000 | 3.54e-08 | 3.44 ± 1.5e-05 [3.44] | 3.44 | 2.08e-09 | 15.1 ± 3.8e-09 [15.1] | 15.1 | 0.2276 | 0.2276* |  |
| 100 | 10 | 0.112 | 9.94 ± 2.5e-04 [9.94] | 9.94 | 2.08e-08 | 15.1 ± 1.1e-10 [15.1] | 15.1 | 0.6578 | 0.6578* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 100 | 19 | 0.0427 | 9.51 ± 1.5e-04 [9.51] | 9.51 | 2.08e-08 | 15.1 ± 1.9e-10 [15.1] | 15.1 | 0.6291 | 0.6291* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 100 | 37 | 0.0157 | 8.93 ± 2.1e-04 [8.93] | 8.93 | 2.08e-08 | 15.1 ± 2.3e-10 [15.1] | 15.1 | 0.5907 | 0.5907* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 100 | 72 | 0.00579 | 8.26 ± 1.1e-04 [8.26] | 8.26 | 2.08e-08 | 15.1 ± 2.9e-10 [15.1] | 15.1 | 0.5466 | 0.5466* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 100 | 139 | 0.00216 | 7.56 ± 1.4e-04 [7.56] | 7.56 | 2.08e-08 | 15.1 ± 5.1e-10 [15.1] | 15.1 | 0.5003 | 0.5003* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 100 | 268 | 0.000806 | 6.86 ± 6.1e-05 [6.86] | 6.86 | 2.08e-08 | 15.1 ± 6.6e-10 [15.1] | 15.1 | 0.4535 | 0.4535* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 100 | 518 | 0.0003 | 6.16 ± 6.1e-05 [6.16] | 6.16 | 2.08e-08 | 15.1 ± 7.1e-10 [15.1] | 15.1 | 0.4074 | 0.4074* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 100 | 1000 | 0.000112 | 5.49 ± 4.7e-05 [5.49] | 5.49 | 2.08e-08 | 15.1 ± 8.3e-10 [15.1] | 15.1 | 0.3634 | 0.3634* |  |
| 100 | 1930 | 4.17e-05 | 4.86 ± 1.0e-05 [4.86] | 4.86 | 2.08e-08 | 15.1 ± 1.9e-09 [15.1] | 15.1 | 0.3213 | 0.3213* |  |
| 100 | 3730 | 1.55e-05 | 4.26 ± 1.2e-05 [4.26] | 4.26 | 2.08e-08 | 15.1 ± 1.6e-09 [15.1] | 15.1 | 0.2815 | 0.2815* |  |
| 100 | 7247 | 5.73e-06 | 3.69 ± 8.3e-06 [3.69] | 3.69 | 2.08e-08 | 15.1 ± 2.9e-09 [15.1] | 15.1 | 0.2444 | 0.2444* |  |
| 100 | 13803 | 2.18e-06 | 3.19 ± 5.4e-06 [3.19] | 3.19 | 2.08e-08 | 15.1 ± 3.7e-09 [15.1] | 15.1 | 0.2113 | 0.2113* |  |
| 100 | 26709 | 8.1e-07 | 2.72 ± 4.3e-06 [2.72] | 2.72 | 2.08e-08 | 15.1 ± 6.6e-09 [15.1] | 15.1 | 0.1798 | 0.1798* |  |
| 100 | 51680 | 3.01e-07 | 2.28 ± 6.6e-06 [2.28] | 2.28 | 2.08e-08 | 15.1 ± 5.9e-09 [15.1] | 15.1 | 0.1509 | 0.1509* |  |
| 100 | 100000 | 1.12e-07 | 1.89 ± 1.9e-06 [1.89] | 1.89 | 2.08e-08 | 15.1 ± 1.4e-08 [15.1] | 15.1 | 0.1249 | 0.1249* |  |
| 1000 | 10 | 0.354 | 7.33 ± 7.7e-05 [7.33] | 7.33 | 2.08e-07 | 15.1 ± 3.4e-10 [15.1] | 15.1 | 0.4847 | 0.4847* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1000 | 19 | 0.135 | 6.87 ± 6.2e-05 [6.87] | 6.87 | 2.08e-07 | 15.1 ± 3.7e-10 [15.1] | 15.1 | 0.4543 | 0.4543* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1000 | 37 | 0.0497 | 6.31 ± 3.8e-05 [6.31] | 6.31 | 2.08e-07 | 15.1 ± 8.0e-10 [15.1] | 15.1 | 0.4172 | 0.4172* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1000 | 72 | 0.0183 | 5.71 ± 3.2e-05 [5.71] | 5.71 | 2.08e-07 | 15.1 ± 1.2e-09 [15.1] | 15.1 | 0.3776 | 0.3776* | FB-GVI: vacuous at this horizon (bound decreases as eta -> 0); run at the cap |
| 1000 | 139 | 0.00682 | 5.11 ± 3.2e-05 [5.11] | 5.11 | 2.08e-07 | 15.1 ± 1.6e-09 [15.1] | 15.1 | 0.3379 | 0.3379* |  |
| 1000 | 268 | 0.00255 | 4.52 ± 1.8e-05 [4.52] | 4.52 | 2.08e-07 | 15.1 ± 2.0e-09 [15.1] | 15.1 | 0.2989 | 0.2989* |  |
| 1000 | 518 | 0.000948 | 3.95 ± 1.5e-05 [3.95] | 3.95 | 2.08e-07 | 15.1 ± 2.5e-09 [15.1] | 15.1 | 0.2616 | 0.2616* |  |
| 1000 | 1000 | 0.000354 | 3.43 ± 7.4e-06 [3.43] | 3.43 | 2.08e-07 | 15.1 ± 3.6e-09 [15.1] | 15.1 | 0.2269 | 0.2269* |  |
| 1000 | 1930 | 0.000132 | 2.94 ± 6.4e-06 [2.94] | 2.94 | 2.08e-07 | 15.1 ± 5.6e-09 [15.1] | 15.1 | 0.1947 | 0.1947* |  |
| 1000 | 3730 | 4.91e-05 | 2.49 ± 5.1e-06 [2.49] | 2.49 | 2.08e-07 | 15.1 ± 7.4e-09 [15.1] | 15.1 | 0.1646 | 0.1646* |  |
| 1000 | 7247 | 1.81e-05 | 2.07 ± 3.7e-06 [2.07] | 2.07 | 2.08e-07 | 15.1 ± 1.2e-08 [15.1] | 15.1 | 0.1371 | 0.1371* |  |
| 1000 | 13803 | 6.89e-06 | 1.71 ± 1.6e-06 [1.71] | 1.71 | 2.08e-07 | 15.1 ± 1.4e-08 [15.1] | 15.1 | 0.1134 | 0.1134* |  |
| 1000 | 26709 | 2.56e-06 | 1.38 ± 2.1e-06 [1.38] | 1.38 | 2.08e-07 | 15.1 ± 1.9e-08 [15.1] | 15.1 | 0.0917 | 0.0917* |  |
| 1000 | 51680 | 9.52e-07 | 1.09 ± 6.6e-07 [1.09] | 1.09 | 2.08e-07 | 15.1 ± 2.5e-08 [15.1] | 15.1 | 0.07232 | 0.07232* |  |
| 1000 | 100000 | 3.54e-07 | 0.835 ± 8.6e-07 [0.835] | 0.835 | 2.08e-07 | 15 ± 4.0e-08 [15] | 15 | 0.0557 | 0.0557* |  |

### 4.3 Equal oracle budget (tuned step)

For every budget $mK$ reached by at least two batch sizes, the best configuration of each method by last-iterate gap (exact expectation).

| oracle calls $mK$ | best BW-FISTA | best FB-GVI | winner |
|---|---|---|---|
| 1000 | 0.588 (m=1, K=1000) | 1.07 (m=1, K=1000) | BW-FISTA |
| 10000 | 0.0717 (m=10, K=1000) | 0.591 (m=10, K=1000) | BW-FISTA |
| 100000 | 7.40e-03 (m=100, K=1000) | 0.0411 (m=1, K=100000) | BW-FISTA |
| 1000000 | 7.90e-04 (m=1000, K=1000) | 6.08e-03 (m=10, K=100000) | BW-FISTA |

### 4.4 Rates

Least-squares slopes of $\log(\text{gap})$ against $\log K$, on the exact expectations. References: exact oracle, convex: $-2$ (Thm A, BW-FISTA) and $-1$ (Diao Thm 5.2, FB-GVI); stochastic, convex: $-1/2$ for both guarantees at their theory steps; stochastic, strongly convex: $\approx -1$ (up to logarithms) for both.

| regime | method | m | slope, all K (points) | slope, K ≥ 1000 (points) | slope of the guarantee |
|---|---|---|---|---|---|
| tuned | BW-FISTA | 1 | -0.48 (15) | -0.537 (8) |  |
| tuned | BW-FISTA | 10 | -0.706 (15) | -0.597 (8) |  |
| tuned | BW-FISTA | 100 | -0.961 (15) | -0.48 (8) |  |
| tuned | BW-FISTA | 1000 | -1.25 (15) | -0.476 (8) |  |
| tuned | FB-GVI | 1 | -0.567 (15) | -0.716 (8) |  |
| tuned | FB-GVI | 10 | -0.8 (15) | -1 (8) |  |
| tuned | FB-GVI | 100 | -1.04 (15) | -1.47 (8) |  |
| tuned | FB-GVI | 1000 | -1.27 (15) | -2.03 (8) |  |
| theory | BW-FISTA | 1 | -0.102 (15) | -0.146 (8) | -0.494 [gap] |
| theory | BW-FISTA | 10 | -0.141 (15) | -0.184 (8) | -0.497 [gap] |
| theory | BW-FISTA | 100 | -0.181 (15) | -0.231 (8) | -0.502 [gap] |
| theory | BW-FISTA | 1000 | -0.233 (15) | -0.305 (8) | -0.511 [gap] |
| theory | FB-GVI | 1 | -5.83e-07 (15) | -1.61e-06 (8) | -6.94e-11 [w2sq] |
| theory | FB-GVI | 10 | -5.83e-06 (15) | -1.61e-05 (8) | -6.94e-10 [w2sq] |
| theory | FB-GVI | 100 | -5.82e-05 (15) | -1.61e-04 (8) | -6.94e-09 [w2sq] |
| theory | FB-GVI | 1000 | -5.76e-04 (15) | -1.59e-03 (8) | -6.94e-08 [w2sq] |

### 4.5 Step selection

A selected step at the **lower** edge means the grid is too narrow (extend `--gamma-min`); the **upper** edge is $h = 1/L$, the largest step any of the guarantees allows, so it is reported but expected with the exact oracle. `held-out / tuning` > 1 measures the optimism of selecting on the tuning seeds. `†`: the selected step's tuning statistic is below 1.00e-20, so the selection is a choice among rounding-noise values (every such step reaches the float floor).

| method | m | K | selected $hL$ | grid edge | tuning mean | held-out mean | held-out / tuning | seconds |
|---|---|---|---|---|---|---|---|---|
| BW-FISTA | 1 | 10 | 1 | upper | 5.9 | 5.8 | 0.983 | 0.0467 |
| BW-FISTA | 1 | 19 | 1 | upper | 4.17 | 3.82 | 0.915 | 0.0551 |
| BW-FISTA | 1 | 37 | 0.75 |  | 2.43 | 2.48 | 1.02 | 0.107 |
| BW-FISTA | 1 | 72 | 0.75 |  | 1.5 | 1.51 | 1.01 | 0.21 |
| BW-FISTA | 1 | 139 | 0.422 |  | 0.972 | 0.996 | 1.03 | 0.449 |
| BW-FISTA | 1 | 268 | 0.422 |  | 0.609 | 0.683 | 1.12 | 0.749 |
| BW-FISTA | 1 | 518 | 0.1 |  | 0.534 | 0.605 | 1.13 | 1.4 |
| BW-FISTA | 1 | 1000 | 0.0562 |  | 0.287 | 0.651 | 2.27 | 2.85 |
| BW-FISTA | 1 | 1930 | 0.0133 |  | 0.271 | 0.579 | 2.14 | 5.98 |
| BW-FISTA | 1 | 3730 | 0.00316 |  | 0.204 | 0.277 | 1.36 | 10.5 |
| BW-FISTA | 1 | 7247 | 0.000422 |  | 0.16 | 0.305 | 1.91 | 20.3 |
| BW-FISTA | 1 | 13803 | 0.000178 |  | 0.109 | 0.13 | 1.2 | 39.3 |
| BW-FISTA | 1 | 26709 | 5.62e-05 |  | 0.0921 | 0.109 | 1.18 | 72 |
| BW-FISTA | 1 | 51680 | 2.37e-05 |  | 0.0449 | 0.0446 | 0.994 | 129 |
| BW-FISTA | 1 | 100000 | 1.78e-05 |  | 0.0291 | 0.0444 | 1.52 | 233 |
| BW-FISTA | 10 | 10 | 1 | upper | 5.21 | 5.27 | 1.01 | 0.037 |
| BW-FISTA | 10 | 19 | 1 | upper | 3.29 | 3.24 | 0.987 | 0.055 |
| BW-FISTA | 10 | 37 | 1 | upper | 1.66 | 1.67 | 1 | 0.104 |
| BW-FISTA | 10 | 72 | 1 | upper | 0.658 | 0.61 | 0.927 | 0.222 |
| BW-FISTA | 10 | 139 | 1 | upper | 0.184 | 0.251 | 1.36 | 0.56 |
| BW-FISTA | 10 | 268 | 0.75 |  | 0.0751 | 0.096 | 1.28 | 0.727 |
| BW-FISTA | 10 | 518 | 0.237 |  | 0.0624 | 0.085 | 1.36 | 1.47 |
| BW-FISTA | 10 | 1000 | 0.0422 |  | 0.0498 | 0.08 | 1.6 | 2.87 |
| BW-FISTA | 10 | 1930 | 0.1 |  | 0.0419 | 0.0713 | 1.7 | 5.27 |
| BW-FISTA | 10 | 3730 | 0.0133 |  | 0.0264 | 0.0469 | 1.77 | 9.98 |
| BW-FISTA | 10 | 7247 | 0.00133 |  | 0.0149 | 0.032 | 2.14 | 19.3 |
| BW-FISTA | 10 | 13803 | 0.000422 |  | 0.018 | 0.0224 | 1.25 | 36.9 |
| BW-FISTA | 10 | 26709 | 0.0001 |  | 8.97e-03 | 0.0133 | 1.48 | 72.1 |
| BW-FISTA | 10 | 51680 | 5.62e-05 |  | 2.88e-03 | 0.0148 | 5.15 | 138 |
| BW-FISTA | 10 | 100000 | 7.5e-06 |  | 3.14e-03 | 3.71e-03 | 1.18 | 247 |
| BW-FISTA | 100 | 10 | 1 | upper | 5.19 | 5.2 | 1 | 0.036 |
| BW-FISTA | 100 | 19 | 1 | upper | 3.17 | 3.17 | 1 | 0.0858 |
| BW-FISTA | 100 | 37 | 1 | upper | 1.58 | 1.58 | 1 | 0.118 |
| BW-FISTA | 100 | 72 | 1 | upper | 0.578 | 0.572 | 0.99 | 0.26 |
| BW-FISTA | 100 | 139 | 1 | upper | 0.114 | 0.117 | 1.02 | 0.377 |
| BW-FISTA | 100 | 268 | 1 | upper | 7.21e-03 | 0.0154 | 2.14 | 0.704 |
| BW-FISTA | 100 | 518 | 0.316 |  | 7.65e-03 | 8.50e-03 | 1.11 | 1.43 |
| BW-FISTA | 100 | 1000 | 0.178 |  | 4.37e-03 | 7.12e-03 | 1.63 | 2.69 |
| BW-FISTA | 100 | 1930 | 0.0237 |  | 4.21e-03 | 6.18e-03 | 1.47 | 5.38 |
| BW-FISTA | 100 | 3730 | 0.0075 |  | 3.39e-03 | 3.56e-03 | 1.05 | 10.8 |
| BW-FISTA | 100 | 7247 | 0.00237 |  | 1.71e-03 | 2.69e-03 | 1.58 | 19.6 |
| BW-FISTA | 100 | 13803 | 0.001 |  | 1.47e-03 | 3.55e-03 | 2.42 | 37.5 |
| BW-FISTA | 100 | 26709 | 0.001 |  | 1.16e-03 | 2.65e-03 | 2.28 | 71.9 |
| BW-FISTA | 100 | 51680 | 5.62e-05 |  | 8.58e-04 | 8.43e-04 | 0.983 | 144 |
| BW-FISTA | 100 | 100000 | 1.33e-05 |  | 4.24e-04 | 6.04e-04 | 1.42 | 288 |
| BW-FISTA | 1000 | 10 | 1 | upper | 5.19 | 5.19 | 1 | 0.0354 |
| BW-FISTA | 1000 | 19 | 1 | upper | 3.16 | 3.16 | 1 | 0.068 |
| BW-FISTA | 1000 | 37 | 1 | upper | 1.57 | 1.57 | 1 | 0.103 |
| BW-FISTA | 1000 | 72 | 1 | upper | 0.562 | 0.562 | 1 | 0.211 |
| BW-FISTA | 1000 | 139 | 1 | upper | 0.104 | 0.104 | 1 | 0.432 |
| BW-FISTA | 1000 | 268 | 1 | upper | 2.56e-03 | 2.10e-03 | 0.818 | 0.837 |
| BW-FISTA | 1000 | 518 | 0.422 |  | 9.09e-04 | 1.06e-03 | 1.17 | 1.44 |
| BW-FISTA | 1000 | 1000 | 0.1 |  | 7.15e-04 | 8.19e-04 | 1.14 | 2.75 |
| BW-FISTA | 1000 | 1930 | 0.075 |  | 6.34e-04 | 5.09e-04 | 0.803 | 5.13 |
| BW-FISTA | 1000 | 3730 | 0.01 |  | 4.70e-04 | 6.38e-04 | 1.36 | 10 |
| BW-FISTA | 1000 | 7247 | 0.00562 |  | 2.51e-04 | 5.04e-04 | 2.01 | 20.9 |
| BW-FISTA | 1000 | 13803 | 0.00178 |  | 2.18e-04 | 2.89e-04 | 1.32 | 41.9 |
| BW-FISTA | 1000 | 26709 | 0.000422 |  | 1.14e-04 | 2.21e-04 | 1.94 | 83.8 |
| BW-FISTA | 1000 | 51680 | 0.0001 |  | 1.07e-04 | 1.56e-04 | 1.45 | 201 |
| BW-FISTA | 1000 | 100000 | 3.16e-05 |  | 5.47e-05 | 6.73e-05 | 1.23 | 518 |
| FB-GVI | 1 | 10 | 1 | upper | 7.48 | 7.39 | 0.988 | 0.0635 |
| FB-GVI | 1 | 19 | 1 | upper | 6.16 | 6.01 | 0.974 | 0.122 |
| FB-GVI | 1 | 37 | 1 | upper | 5.1 | 4.75 | 0.932 | 0.177 |
| FB-GVI | 1 | 72 | 1 | upper | 3.83 | 3.58 | 0.936 | 0.373 |
| FB-GVI | 1 | 139 | 1 | upper | 2.8 | 2.82 | 1.01 | 0.71 |
| FB-GVI | 1 | 268 | 0.75 |  | 2.21 | 2.19 | 0.987 | 1.39 |
| FB-GVI | 1 | 518 | 1 | upper | 1.51 | 1.54 | 1.02 | 2.56 |
| FB-GVI | 1 | 1000 | 0.75 |  | 1.06 | 1.14 | 1.08 | 4.91 |
| FB-GVI | 1 | 1930 | 0.75 |  | 0.683 | 0.618 | 0.905 | 9.63 |
| FB-GVI | 1 | 3730 | 0.422 |  | 0.53 | 0.459 | 0.866 | 18.4 |
| FB-GVI | 1 | 7247 | 0.422 |  | 0.324 | 0.325 | 1 | 35.5 |
| FB-GVI | 1 | 13803 | 0.237 |  | 0.236 | 0.203 | 0.861 | 63.5 |
| FB-GVI | 1 | 26709 | 0.237 |  | 0.111 | 0.0738 | 0.666 | 111 |
| FB-GVI | 1 | 51680 | 0.133 |  | 0.0918 | 0.0676 | 0.737 | 201 |
| FB-GVI | 1 | 100000 | 0.075 |  | 0.0621 | 0.052 | 0.838 | 367 |
| FB-GVI | 10 | 10 | 1 | upper | 6.89 | 6.94 | 1.01 | 0.0817 |
| FB-GVI | 10 | 19 | 1 | upper | 5.61 | 5.57 | 0.993 | 0.0955 |
| FB-GVI | 10 | 37 | 1 | upper | 4.32 | 4.33 | 1 | 0.188 |
| FB-GVI | 10 | 72 | 1 | upper | 3.24 | 3.2 | 0.986 | 0.336 |
| FB-GVI | 10 | 139 | 1 | upper | 2.31 | 2.38 | 1.03 | 0.686 |
| FB-GVI | 10 | 268 | 1 | upper | 1.6 | 1.61 | 1.01 | 1.33 |
| FB-GVI | 10 | 518 | 1 | upper | 0.991 | 0.997 | 1.01 | 2.47 |
| FB-GVI | 10 | 1000 | 1 | upper | 0.565 | 0.588 | 1.04 | 4.97 |
| FB-GVI | 10 | 1930 | 1 | upper | 0.319 | 0.306 | 0.96 | 9.07 |
| FB-GVI | 10 | 3730 | 1 | upper | 0.175 | 0.152 | 0.868 | 17.4 |
| FB-GVI | 10 | 7247 | 0.75 |  | 0.0966 | 0.0751 | 0.777 | 33.3 |
| FB-GVI | 10 | 13803 | 0.562 |  | 0.0333 | 0.042 | 1.26 | 63.3 |
| FB-GVI | 10 | 26709 | 0.422 |  | 0.0162 | 0.0152 | 0.941 | 123 |
| FB-GVI | 10 | 51680 | 0.237 |  | 7.23e-03 | 0.0165 | 2.28 | 211 |
| FB-GVI | 10 | 100000 | 0.133 |  | 5.16e-03 | 4.82e-03 | 0.933 | 381 |
| FB-GVI | 100 | 10 | 1 | upper | 6.87 | 6.87 | 1 | 0.0789 |
| FB-GVI | 100 | 19 | 1 | upper | 5.51 | 5.52 | 1 | 0.167 |
| FB-GVI | 100 | 37 | 1 | upper | 4.26 | 4.26 | 1 | 0.179 |
| FB-GVI | 100 | 72 | 1 | upper | 3.19 | 3.18 | 0.999 | 0.375 |
| FB-GVI | 100 | 139 | 1 | upper | 2.28 | 2.28 | 1 | 0.677 |
| FB-GVI | 100 | 268 | 1 | upper | 1.54 | 1.55 | 1 | 1.32 |
| FB-GVI | 100 | 518 | 1 | upper | 0.96 | 0.965 | 1 | 2.49 |
| FB-GVI | 100 | 1000 | 1 | upper | 0.54 | 0.535 | 0.991 | 4.98 |
| FB-GVI | 100 | 1930 | 1 | upper | 0.249 | 0.253 | 1.01 | 9.4 |
| FB-GVI | 100 | 3730 | 1 | upper | 0.0919 | 0.0918 | 0.999 | 17.7 |
| FB-GVI | 100 | 7247 | 1 | upper | 0.0215 | 0.0245 | 1.14 | 33.3 |
| FB-GVI | 100 | 13803 | 1 | upper | 7.01e-03 | 8.28e-03 | 1.18 | 62.9 |
| FB-GVI | 100 | 26709 | 0.562 |  | 4.73e-03 | 2.54e-03 | 0.538 | 121 |
| FB-GVI | 100 | 51680 | 0.422 |  | 1.69e-03 | 1.74e-03 | 1.03 | 240 |
| FB-GVI | 100 | 100000 | 0.178 |  | 8.78e-04 | 9.45e-04 | 1.08 | 469 |
| FB-GVI | 1000 | 10 | 1 | upper | 6.86 | 6.87 | 1 | 0.0537 |
| FB-GVI | 1000 | 19 | 1 | upper | 5.51 | 5.51 | 1 | 0.104 |
| FB-GVI | 1000 | 37 | 1 | upper | 4.26 | 4.26 | 1 | 0.189 |
| FB-GVI | 1000 | 72 | 1 | upper | 3.18 | 3.18 | 1 | 0.355 |
| FB-GVI | 1000 | 139 | 1 | upper | 2.27 | 2.27 | 1 | 0.694 |
| FB-GVI | 1000 | 268 | 1 | upper | 1.54 | 1.54 | 1 | 1.28 |
| FB-GVI | 1000 | 518 | 1 | upper | 0.957 | 0.957 | 1 | 2.11 |
| FB-GVI | 1000 | 1000 | 1 | upper | 0.531 | 0.531 | 1 | 5.05 |
| FB-GVI | 1000 | 1930 | 1 | upper | 0.247 | 0.247 | 1 | 9.08 |
| FB-GVI | 1000 | 3730 | 1 | upper | 0.0858 | 0.0859 | 1 | 17.3 |
| FB-GVI | 1000 | 7247 | 1 | upper | 0.0169 | 0.0172 | 1.02 | 34.4 |
| FB-GVI | 1000 | 13803 | 1 | upper | 1.67e-03 | 1.60e-03 | 0.955 | 68.6 |
| FB-GVI | 1000 | 26709 | 1 | upper | 6.15e-04 | 4.95e-04 | 0.806 | 135 |
| FB-GVI | 1000 | 51680 | 0.422 |  | 1.84e-04 | 1.98e-04 | 1.08 | 287 |
| FB-GVI | 1000 | 100000 | 0.237 |  | 1.21e-04 | 1.29e-04 | 1.06 | 617 |

## 5. Theory checks

180 checks: **180 pass, 0 inconclusive, 0 unresolved, 0 violations.** `ratio` = measured / guaranteed (exact expectation on the quadratic: a float64 recursion on the errors, with no floor and a relative precision of about $K\cdot 10^{-15}$ for FB-GVI and $K^2\cdot 10^{-16}$ for BW-FISTA; deterministic value with the exact oracle; Monte Carlo mean otherwise). `unresolved`: a deterministic float64 value above a bound that lies below 1.00e-20, where float64 cannot decide. A check exists only where the statement's step conditions hold at the evaluated step; tuned steps above a theorem's cap are not covered by it.

| method | regime | quantity | statement | checks | pass | inconcl. / unres. | violation | max ratio (at) | median ratio |
|---|---|---|---|---|---|---|---|---|---|
| BW-FISTA | theory | F(μ_K) − F* | Thm B (conference) | 60 | 60 | 0 | 0 | 0.0279 (m=1000, K=100000) | 3.27e-03 |
| BW-FISTA | theory | ‖T_K − T*‖² | Thm B (conference) | 60 | 60 | 0 | 0 | 8.09e-03 (m=1000, K=100000) | 2.92e-04 |
| FB-GVI | theory | W₂²(μ_K, μ*) | Diao Thm 5.8 (proof form) | 60 | 60 | 0 | 0 | 1 (m=1, K=10) | 1 |

## 6. Simulation sanity check (quadratic)

Monte Carlo mean gap against its exact expectation over 240 (method, regime, m, K) cells: max $|z|$ = 2.84 with $z = (\bar g - \mathbb E g)/\sqrt{\mathrm{sd}(g)^2/n + (\tau_K\,\mathbb E g)^2}$, the exact standard deviation and the float64 resolution of the comparison $\tau_K = 10^{-9} + K^2\varepsilon$, $\varepsilon = 2^{-52}$ (the runs' evaluation of the gap, and the recursion's rounding, which grows like $K$ and, under momentum, like $K^2$; see `exact_quadratic.py`). In 62 cells $\tau_K\,\mathbb E g$ exceeds the standard error (steps so small that the oracle noise is negligible): there the comparison tests float64, not the Monte Carlo. The gap is skewed, so $|z|$ of 3–4 is unremarkable at $n \le 16$; none above 4.

## 7. Findings (extracted automatically)

* No theory check is violated: 180/180 pass.
* BW-FISTA, theory step, F(μ_K) − F* vs Thm B (conference): measured/guaranteed in [1.36e-04, 0.0279] — conservative by a factor 35.9 or more.
* BW-FISTA, theory step, ‖T_K − T*‖² vs Thm B (conference): measured/guaranteed in [6.44e-06, 8.09e-03] — conservative by a factor 124 or more.
* FB-GVI, theory step, W₂²(μ_K, μ*) vs Diao Thm 5.8 (proof form): measured/guaranteed in [0.999, 1].
* BW-FISTA, theory step: the Thm B (conference) guarantee on F(μ_K) − F* is (near-)vacuous — at least 99% of its value at $\mu_0$ (15.1) — in 60/60 cells.
* BW-FISTA, theory step: the Thm B (conference) guarantee on ‖T_K − T*‖² is (near-)vacuous — at least 99% of its value at $\mu_0$ (1.33e+04) — in 60/60 cells.
* FB-GVI, theory step: the Diao Thm 5.8 (proof form) guarantee on W₂²(μ_K, μ*) is (near-)vacuous — at least 99% of its value at $\mu_0$ (1.33e+04) — in 60/60 cells.
* BW-FISTA, theory step: no progress in 2/60 cells — the prescribed step ($hL \le 0.0112$ there) is so small that the mean gap stays within 10% of $\mathcal F(\mu_0) - \mathcal F^\star = 15.1$.
* FB-GVI, theory step: no progress in 60/60 cells — the prescribed step ($hL \le 2.08e-07$ there) is so small that the mean gap stays within 10% of $\mathcal F(\mu_0) - \mathcal F^\star = 15.1$.
* BW-FISTA, tuned step: a guarantee applies in 0/60 cells; in the others the selected step exceeds every applicable theorem's step cap.
* FB-GVI, tuned step: a guarantee applies in 0/60 cells; in the others the selected step exceeds every applicable theorem's step cap.
* Tuned steps: BW-FISTA has the smaller expected last-iterate gap in 59/60 cells; FB-GVI wins at (m=1, K=100000).
* Paired over the shared seeds, the difference is significant (2 se) in 47 cells in favour of BW-FISTA and 0 in favour of FB-GVI.
* Largest BW-FISTA advantage (tuned): gap ratio 9.80e-04 at (m=1000, K=518).
* Noise-free tuning (best expected gap over the grid): BW-FISTA is better in 60/60 cells.
* At equal oracle budget $mK$ (best batch size per method), BW-FISTA wins 4/4 budgets.
* Log-log slopes of the tuned gap over the upper half of the horizons: BW-FISTA m=1 -0.537; BW-FISTA m=10 -0.597; BW-FISTA m=100 -0.48; BW-FISTA m=1000 -0.476; FB-GVI m=1 -0.716; FB-GVI m=10 -1; FB-GVI m=100 -1.47; FB-GVI m=1000 -2.03.
* FB-GVI theory step: vacuous at this horizon (bound decreases as eta -> 0); run at the cap.

## 8. Figures

Hue and line style = method (BW-FISTA blue solid, FB-GVI orange dashed); lightness = batch size; grey dotted = guarantees. Markers: means over the held-out seeds; whiskers: interquartile range. PDFs next to the PNGs.

**gap_tuned_m1** — last-iterate gap with the tuned step, against the horizon

![gap_tuned_m1](figures/gap_tuned_m1.png)

**w2sq_tuned_m1** — last-iterate $W_2^2$ with the tuned step

![w2sq_tuned_m1](figures/w2sq_tuned_m1.png)

**gap_theory_m1** — last-iterate gap with the theory step, and the guarantees at that step

![gap_theory_m1](figures/gap_theory_m1.png)

**steps_m1** — selected (filled) and prescribed (hollow) steps

![steps_m1](figures/steps_m1.png)

**bound_ratio_m1** — measured / guaranteed at the theory step (below 1: the guarantee holds)

![bound_ratio_m1](figures/bound_ratio_m1.png)

**gap_tuned_m10** — last-iterate gap with the tuned step, against the horizon

![gap_tuned_m10](figures/gap_tuned_m10.png)

**w2sq_tuned_m10** — last-iterate $W_2^2$ with the tuned step

![w2sq_tuned_m10](figures/w2sq_tuned_m10.png)

**gap_theory_m10** — last-iterate gap with the theory step, and the guarantees at that step

![gap_theory_m10](figures/gap_theory_m10.png)

**steps_m10** — selected (filled) and prescribed (hollow) steps

![steps_m10](figures/steps_m10.png)

**bound_ratio_m10** — measured / guaranteed at the theory step (below 1: the guarantee holds)

![bound_ratio_m10](figures/bound_ratio_m10.png)

**gap_tuned_m100** — last-iterate gap with the tuned step, against the horizon

![gap_tuned_m100](figures/gap_tuned_m100.png)

**w2sq_tuned_m100** — last-iterate $W_2^2$ with the tuned step

![w2sq_tuned_m100](figures/w2sq_tuned_m100.png)

**gap_theory_m100** — last-iterate gap with the theory step, and the guarantees at that step

![gap_theory_m100](figures/gap_theory_m100.png)

**steps_m100** — selected (filled) and prescribed (hollow) steps

![steps_m100](figures/steps_m100.png)

**bound_ratio_m100** — measured / guaranteed at the theory step (below 1: the guarantee holds)

![bound_ratio_m100](figures/bound_ratio_m100.png)

**gap_tuned_m1000** — last-iterate gap with the tuned step, against the horizon

![gap_tuned_m1000](figures/gap_tuned_m1000.png)

**w2sq_tuned_m1000** — last-iterate $W_2^2$ with the tuned step

![w2sq_tuned_m1000](figures/w2sq_tuned_m1000.png)

**gap_theory_m1000** — last-iterate gap with the theory step, and the guarantees at that step

![gap_theory_m1000](figures/gap_theory_m1000.png)

**steps_m1000** — selected (filled) and prescribed (hollow) steps

![steps_m1000](figures/steps_m1000.png)

**bound_ratio_m1000** — measured / guaranteed at the theory step (below 1: the guarantee holds)

![bound_ratio_m1000](figures/bound_ratio_m1000.png)

**gap_vs_calls_tuned** — gap against the oracle budget $mK$, all batch sizes

![gap_vs_calls_tuned](figures/gap_vs_calls_tuned.png)
