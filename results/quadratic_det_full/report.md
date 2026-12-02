# vi_bench — quadratic, exact oracle

Preset `full`, config digest `b6fed1b5fcfb`, constants `manuscript`, master seed 0. Run 2026-11-29 19:10:42 → 2026-11-29 19:11:33 (50.8 s). Command: `python -m vi_bench run --preset full --jobs 16 --split --problem quadratic --oracle det --out results_new_theorems/quadratic_det_full`. Report built 2026-11-29 19:11:35. Raw rows: `tuning.csv`, `selection.csv`, `eval.csv`, `summary.csv`, `checks.csv`; constants and theory steps: `problem.json`.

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

**Oracle.** Exact: $\mathbb E_{\mu}[\nabla V]$ and $\mathbb E_\mu[\nabla^2 V]$ at the current (extrapolated) point.

## 2. Methods

* **BW-FISTA** (W-FISTA on the Bures–Wasserstein lift): forward step on the potential energy at the extrapolated point, backward (proximal) step on the negative entropy, extrapolation with the Chambolle–Pock weights that cover the convex and the strongly convex case at once: $q = \alpha h$ with $\alpha = 1.00e-04$ (the problem's modulus), $t_0 = 0$, $t_{k+1} = \tfrac12\big(1 - q t_k^2 + \sqrt{(1 - q t_k^2)^2 + 4t_k^2}\big)$, $\beta_k = \frac{t_k - 1}{t_{k+1}}\cdot\frac{1 - q t_{k+1}}{1 - q}$. For $q = 0$ these are Beck–Teboulle's weights.
* **FB-GVI** (Diao, Balasubramanian, Chewi & Salim, ICML 2023): the same forward step at the current iterate followed by the JKO step of the entropy, no momentum.

## 3. Protocol (fresh runs, last iterate)

* Horizons $K \in \{10, 19, 37, 72, 139, 268, 518, 1000, 1930, 3730, 7247, 13803, 26709, 51680, 100000\}$. **Every reported number comes from a fresh run of exactly $K$ iterations started at $\mu_0$**; no horizon reuses the prefix of a longer run, and only the last iterate $\mu_K$ is reported (the guarantees are last-iterate guarantees; the one exception, Diao et al.'s best-iterate Thm 5.7, is labelled).
* **Tuned step.** Grid $hL \in [1.00e-08, 1]$, 65 log-spaced values. Each value is run once; the step with the smallest **mean** last-iterate gap is selected (a diverged run counts as $+\infty$).
* **Theory step.** BW-FISTA: Thm A ($h = 1/L$) with the exact oracle, otherwise the minimiser of Thm B's bound at horizon $K$ over its admissible steps. FB-GVI: $\eta = 1/L$ with the exact oracle (Diao Thm 5.2/5.4), otherwise the minimiser of Diao Thm 5.7 (convex; best iterate) or 5.8 (strongly convex) in the form their proofs establish, with the batch-$m$ variance (our extension).
* **Evaluation.** With the exact oracle the runs are deterministic: the tuned and theory steps are rerun once.
* **Theory checks.** Every guarantee whose step conditions hold at the evaluated $(K, h)$ is compared with the measured quantity: exact expectations on the quadratic, deterministic values with the exact oracle, otherwise the Monte Carlo mean (`pass` if mean ≤ bound, `inconclusive` if only mean − 3 se ≤ bound, `VIOLATION` otherwise). Diao et al.'s best-iterate bound is compared with the minimum over 40 log-spaced iterations, which is at least the minimum over all iterations, so a pass is conclusive.

## 4. Results

Simulated gaps are the values of the float64 runs. `†` marks a value below 1.00e-20, i.e. float64 rounding noise (long runs plateau at 1e-29..1e-25). `E gap` is the exact expectation from the closed-form recursion (no Monte Carlo error and no float floor), and `BW/FB` is its ratio (< 1: BW-FISTA better).

### 4.1 Tuned step

| K | BW-FISTA $hL$ | BW-FISTA gap | BW-FISTA E gap | FB-GVI $hL$ | FB-GVI gap | FB-GVI E gap | BW/FB |
|---|---|---|---|---|---|---|---|
| 10 | 1 (grid max) | 5.19 | 5.19 | 1 (grid max) | 6.86 | 6.86 | 0.7556 |
| 19 | 1 (grid max) | 3.16 | 3.16 | 1 (grid max) | 5.51 | 5.51 | 0.5739 |
| 37 | 1 (grid max) | 1.57 | 1.57 | 1 (grid max) | 4.26 | 4.26 | 0.3684 |
| 72 | 1 (grid max) | 0.561 | 0.561 | 1 (grid max) | 3.18 | 3.18 | 0.1767 |
| 139 | 1 (grid max) | 0.103 | 0.103 | 1 (grid max) | 2.27 | 2.27 | 0.04523 |
| 268 | 1 (grid max) | 1.02e-03 | 1.02e-03 | 1 (grid max) | 1.54 | 1.54 | 6.605e-04 |
| 518 | 1 (grid max) | 2.08e-05 | 2.08e-05 | 1 (grid max) | 0.956 | 0.956 | 2.173e-05 |
| 1000 | 1 (grid max) | 3.49e-10 | 3.49e-10 | 1 (grid max) | 0.531 | 0.531 | 6.568e-10 |
| 1930 | 1 (grid max) | 1.73e-18 | 1.73e-18 | 1 (grid max) | 0.247 | 0.247 | 7.010e-18 |
| 3730 | 0.75 † | 3.11e-25† | 2.28e-29 | 1 (grid max) | 0.0854 | 0.0854 | 2.673e-28 |
| 7247 | 0.75 † | 2.67e-25† | 2.06e-57 | 1 (grid max) | 0.0164 | 0.0164 | 1.252e-55 |
| 13803 | 0.75 † | 2.61e-25† | 3.03e-107 | 1 (grid max) | 1.05e-03 | 1.05e-03 | 2.897e-104 |
| 26709 | 1 (grid max) † | 3.12e-25† | 1.19e-235 | 1 (grid max) | 5.75e-06 | 5.75e-06 | 2.062e-230 |
| 51680 | 1 (grid max) † | 1.51e-25† | 0 | 1 (grid max) | 2.64e-10 | 2.64e-10 | 0 |
| 100000 | 1 (grid max) † | 1.07e-25† | 0 | 1 (grid max) | 3.39e-17 | 3.39e-17 | 0 |

### 4.1b Noise-free tuning (quadratic)

The smallest **expected** last-iterate gap over the same step grid (exact recursion) and the step that attains it: the comparison of the methods with the tuning noise removed. `tuned / best` is the expected gap at the step selected on the tuning seeds divided by this optimum (1 = the seeds found the best grid step).

| K | BW-FISTA best $hL$ | BW-FISTA best E gap | BW-FISTA tuned / best | FB-GVI best $hL$ | FB-GVI best E gap | FB-GVI tuned / best | BW/FB (best) |
|---|---|---|---|---|---|---|---|
| 10 | 1 | 5.19 | 1 | 1 | 6.86 | 1 | 0.7556 |
| 19 | 1 | 3.16 | 1 | 1 | 5.51 | 1 | 0.5739 |
| 37 | 1 | 1.57 | 1 | 1 | 4.26 | 1 | 0.3684 |
| 72 | 1 | 0.561 | 1 | 1 | 3.18 | 1 | 0.1767 |
| 139 | 1 | 0.103 | 1 | 1 | 2.27 | 1 | 0.04523 |
| 268 | 1 | 1.02e-03 | 1 | 1 | 1.54 | 1 | 6.605e-04 |
| 518 | 1 | 2.08e-05 | 1 | 1 | 0.956 | 1 | 2.173e-05 |
| 1000 | 1 | 3.49e-10 | 1 | 1 | 0.531 | 1 | 6.568e-10 |
| 1930 | 1 | 1.73e-18 | 1 | 1 | 0.247 | 1 | 7.010e-18 |
| 3730 | 1 | 3.14e-34 | 7.26e+04 | 1 | 0.0854 | 1 | 3.681e-33 |
| 7247 | 1 | 6.19e-66 | 3.32e+08 | 1 | 0.0164 | 1 | 3.771e-64 |
| 13803 | 1 | 6.02e-123 | 5.03e+15 | 1 | 1.05e-03 | 1 | 5.759e-120 |
| 26709 | 1 | 1.19e-235 | 1 | 1 | 5.75e-06 | 1 | 2.062e-230 |
| 51680 | 0.562 | 0 | – | 1 | 2.64e-10 | 1 | 0 |
| 100000 | 0.178 | 0 | – | 1 | 3.39e-17 | 1 | 0 |

### 4.2 Theory step

| K | BW-FISTA $hL$ | BW-FISTA gap | BW-FISTA E gap | FB-GVI $hL$ | FB-GVI gap | FB-GVI E gap | BW/FB | notes |
|---|---|---|---|---|---|---|---|---|
| 10 | 1 | 5.19 | 5.19 | 1 | 6.86 | 6.86 | 0.7556 |  |
| 19 | 1 | 3.16 | 3.16 | 1 | 5.51 | 5.51 | 0.5739 |  |
| 37 | 1 | 1.57 | 1.57 | 1 | 4.26 | 4.26 | 0.3684 |  |
| 72 | 1 | 0.561 | 0.561 | 1 | 3.18 | 3.18 | 0.1767 |  |
| 139 | 1 | 0.103 | 0.103 | 1 | 2.27 | 2.27 | 0.04523 |  |
| 268 | 1 | 1.02e-03 | 1.02e-03 | 1 | 1.54 | 1.54 | 6.605e-04 |  |
| 518 | 1 | 2.08e-05 | 2.08e-05 | 1 | 0.956 | 0.956 | 2.173e-05 |  |
| 1000 | 1 | 3.49e-10 | 3.49e-10 | 1 | 0.531 | 0.531 | 6.568e-10 |  |
| 1930 | 1 | 1.73e-18 | 1.73e-18 | 1 | 0.247 | 0.247 | 7.010e-18 |  |
| 3730 | 1 | 7.14e-25† | 3.14e-34 | 1 | 0.0854 | 0.0854 | 3.681e-33 |  |
| 7247 | 1 | 6.41e-25† | 6.19e-66 | 1 | 0.0164 | 0.0164 | 3.771e-64 |  |
| 13803 | 1 | 2.42e-24† | 6.02e-123 | 1 | 1.05e-03 | 1.05e-03 | 5.759e-120 |  |
| 26709 | 1 | 3.12e-25† | 1.19e-235 | 1 | 5.75e-06 | 5.75e-06 | 2.062e-230 |  |
| 51680 | 1 | 1.51e-25† | 0 | 1 | 2.64e-10 | 2.64e-10 | 0 |  |
| 100000 | 1 | 1.07e-25† | 0 | 1 | 3.39e-17 | 3.39e-17 | 0 |  |

### 4.4 Rates

Least-squares slopes of $\log(\text{gap})$ against $\log K$, on the exact expectations. References: exact oracle, convex: $-2$ (Thm A, BW-FISTA) and $-1$ (Diao Thm 5.2, FB-GVI); stochastic, convex: $-1/2$ for both guarantees at their theory steps; stochastic, strongly convex: $\approx -1$ (up to logarithms) for both. With the exact oracle and $\alpha > 0$ convergence is linear, so the last two columns fit $\text{gap} \approx C\rho^K$ instead (the gap is quadratic in the distance, so $\rho$ can be the square of the distance factor).

| regime | method | slope, all K (points) | slope, K ≥ 1000 (points) | slope of the guarantee | fitted factor ρ per iteration | guarantee's factor at that step |
|---|---|---|---|---|---|---|
| tuned | BW-FISTA | -44.2 (13) | -142 (6) |  | 0.9804 (13) | 1 − √(αh) = 0.99 |
| tuned | FB-GVI | -2.95 (15) | -7.17 (8) |  | 0.9996 (15) | 1 − αh = 0.9999 |
| theory | BW-FISTA | -46.6 (13) | -147 (6) | -35.3 [gap] | 0.9799 (13) | 1 − √(αh) = 0.99 |
| theory | FB-GVI | -2.95 (15) | -7.17 (8) | -0.666 [w2sq] | 0.9996 (15) | 1 − αh = 0.9999 |

### 4.5 Step selection

A selected step at the **lower** edge means the grid is too narrow (extend `--gamma-min`); the **upper** edge is $h = 1/L$, the largest step any of the guarantees allows, so it is reported but expected with the exact oracle. `held-out / tuning` > 1 measures the optimism of selecting on the tuning seeds. `†`: the selected step's tuning statistic is below 1.00e-20, so the selection is a choice among rounding-noise values (every such step reaches the float floor).

| method | K | selected $hL$ | grid edge | tuning mean | held-out mean | held-out / tuning | seconds |
|---|---|---|---|---|---|---|---|
| BW-FISTA | 10 | 1 | upper | 5.19 | 5.19 | 1 | 5.99e-03 |
| BW-FISTA | 19 | 1 | upper | 3.16 | 3.16 | 1 | 0.0101 |
| BW-FISTA | 37 | 1 | upper | 1.57 | 1.57 | 1 | 0.0284 |
| BW-FISTA | 72 | 1 | upper | 0.561 | 0.561 | 1 | 0.0559 |
| BW-FISTA | 139 | 1 | upper | 0.103 | 0.103 | 1 | 0.0839 |
| BW-FISTA | 268 | 1 | upper | 1.02e-03 | 1.02e-03 | 1 | 0.187 |
| BW-FISTA | 518 | 1 | upper | 2.08e-05 | 2.08e-05 | 1 | 0.265 |
| BW-FISTA | 1000 | 1 | upper | 3.49e-10 | 3.49e-10 | 1 | 0.48 |
| BW-FISTA | 1930 | 1 | upper | 1.73e-18 | 1.73e-18 | 1 | 0.88 |
| BW-FISTA | 3730 | 0.75 † |  | 3.11e-25 | 3.11e-25 | 1 | 1.9 |
| BW-FISTA | 7247 | 0.75 † |  | 2.67e-25 | 2.67e-25 | 1 | 3.89 |
| BW-FISTA | 13803 | 0.75 † |  | 2.61e-25 | 2.61e-25 | 1 | 8.29 |
| BW-FISTA | 26709 | 1 † | upper | 3.12e-25 | 3.12e-25 | 1 | 20.6 |
| BW-FISTA | 51680 | 1 † | upper | 1.51e-25 | 1.51e-25 | 1 | 57.7 |
| BW-FISTA | 100000 | 1 † | upper | 1.07e-25 | 1.07e-25 | 1 | 193 |
| FB-GVI | 10 | 1 | upper | 6.86 | 6.86 | 1 | 7.40e-03 |
| FB-GVI | 19 | 1 | upper | 5.51 | 5.51 | 1 | 0.0123 |
| FB-GVI | 37 | 1 | upper | 4.26 | 4.26 | 1 | 0.0225 |
| FB-GVI | 72 | 1 | upper | 3.18 | 3.18 | 1 | 0.0538 |
| FB-GVI | 139 | 1 | upper | 2.27 | 2.27 | 1 | 0.0896 |
| FB-GVI | 268 | 1 | upper | 1.54 | 1.54 | 1 | 0.226 |
| FB-GVI | 518 | 1 | upper | 0.956 | 0.956 | 1 | 0.375 |
| FB-GVI | 1000 | 1 | upper | 0.531 | 0.531 | 1 | 0.703 |
| FB-GVI | 1930 | 1 | upper | 0.247 | 0.247 | 1 | 1.27 |
| FB-GVI | 3730 | 1 | upper | 0.0854 | 0.0854 | 1 | 2.44 |
| FB-GVI | 7247 | 1 | upper | 0.0164 | 0.0164 | 1 | 5.01 |
| FB-GVI | 13803 | 1 | upper | 1.05e-03 | 1.05e-03 | 1 | 10.1 |
| FB-GVI | 26709 | 1 | upper | 5.75e-06 | 5.75e-06 | 1 | 23 |
| FB-GVI | 51680 | 1 | upper | 2.64e-10 | 2.64e-10 | 1 | 55 |
| FB-GVI | 100000 | 1 | upper | 3.39e-17 | 3.39e-17 | 1 | 169 |

## 5. Theory checks

120 checks: **120 pass, 0 inconclusive, 0 unresolved, 0 violations.** `ratio` = measured / guaranteed (exact expectation on the quadratic: a float64 recursion on the errors, with no floor and a relative precision of about $K\cdot 10^{-15}$ for FB-GVI and $K^2\cdot 10^{-16}$ for BW-FISTA; deterministic value with the exact oracle; Monte Carlo mean otherwise). `unresolved`: a deterministic float64 value above a bound that lies below 1.00e-20, where float64 cannot decide. A check exists only where the statement's step conditions hold at the evaluated step; tuned steps above a theorem's cap are not covered by it.

| method | regime | quantity | statement | checks | pass | inconcl. / unres. | violation | max ratio (at) | median ratio |
|---|---|---|---|---|---|---|---|---|---|
| BW-FISTA | theory | F(μ_K) − F* | Thm A | 15 | 15 | 0 | 0 | 0.0406 (K=72) | 4.91e-07 |
| BW-FISTA | theory | ‖T_K − T*‖² | Thm A | 15 | 15 | 0 | 0 | 0.0168 (K=139) | 2.44e-07 |
| BW-FISTA | tuned | F(μ_K) − F* | Thm A | 15 | 15 | 0 | 0 | 0.0406 (K=72) | 4.91e-07 |
| BW-FISTA | tuned | ‖T_K − T*‖² | Thm A | 15 | 15 | 0 | 0 | 0.0168 (K=139) | 2.44e-07 |
| FB-GVI | theory | F(μ_K) − F* | Diao Lemma 5.1 (derived) | 15 | 15 | 0 | 0 | 1.04e-03 (K=10) | 8.84e-05 |
| FB-GVI | theory | W₂²(μ_K, μ*) | Diao Thm 5.4 | 15 | 15 | 0 | 0 | 0.904 (K=10) | 0.292 |
| FB-GVI | tuned | F(μ_K) − F* | Diao Lemma 5.1 (derived) | 15 | 15 | 0 | 0 | 1.04e-03 (K=10) | 8.84e-05 |
| FB-GVI | tuned | W₂²(μ_K, μ*) | Diao Thm 5.4 | 15 | 15 | 0 | 0 | 0.904 (K=10) | 0.292 |

## 6. Simulation sanity check (quadratic)

Deterministic runs against the exact recursion: max relative difference 8.01e-04 over 48 cells with gap > 1.00e-20.

## 7. Findings (extracted automatically)

* No theory check is violated: 120/120 pass.
* BW-FISTA, theory step, F(μ_K) − F* vs Thm A: measured/guaranteed in [7.98e-174, 0.0406] — conservative by a factor 24.6 or more.
* BW-FISTA, theory step, ‖T_K − T*‖² vs Thm A: measured/guaranteed in [7.97e-174, 0.0168] — conservative by a factor 59.5 or more.
* FB-GVI, theory step, F(μ_K) − F* vs Diao Lemma 5.1 (derived): measured/guaranteed in [1.13e-16, 1.04e-03] — conservative by a factor 965 or more.
* FB-GVI, theory step, W₂²(μ_K, μ*) vs Diao Thm 5.4: measured/guaranteed in [1.11e-12, 0.904].
* BW-FISTA, theory step: the Thm A guarantee on F(μ_K) − F* is (near-)vacuous — at least 99% of its value at $\mu_0$ (15.1) — in 3/15 cells.
* BW-FISTA, theory step: the Thm A guarantee on ‖T_K − T*‖² is (near-)vacuous — at least 99% of its value at $\mu_0$ (1.33e+04) — in 5/15 cells.
* BW-FISTA, tuned step: the Thm A guarantee on F(μ_K) − F* is (near-)vacuous — at least 99% of its value at $\mu_0$ (15.1) — in 3/15 cells.
* BW-FISTA, tuned step: the Thm A guarantee on ‖T_K − T*‖² is (near-)vacuous — at least 99% of its value at $\mu_0$ (1.33e+04) — in 5/15 cells.
* FB-GVI, theory step: the Diao Lemma 5.1 (derived) guarantee on F(μ_K) − F* is (near-)vacuous — at least 99% of its value at $\mu_0$ (15.1) — in 14/15 cells.
* FB-GVI, theory step: the Diao Thm 5.4 guarantee on W₂²(μ_K, μ*) is (near-)vacuous — at least 99% of its value at $\mu_0$ (1.33e+04) — in 4/15 cells.
* FB-GVI, tuned step: the Diao Lemma 5.1 (derived) guarantee on F(μ_K) − F* is (near-)vacuous — at least 99% of its value at $\mu_0$ (15.1) — in 14/15 cells.
* FB-GVI, tuned step: the Diao Thm 5.4 guarantee on W₂²(μ_K, μ*) is (near-)vacuous — at least 99% of its value at $\mu_0$ (1.33e+04) — in 4/15 cells.
* Tuned steps: BW-FISTA has the smaller expected last-iterate gap in 15/15 cells.
* Largest BW-FISTA advantage (tuned): gap ratio 2.06e-230 at K=26709.
* Noise-free tuning (best expected gap over the grid): BW-FISTA is better in 15/15 cells.
* Log-log slopes of the tuned gap over the upper half of the horizons: BW-FISTA -142; FB-GVI -7.17.
* 6 tuned step(s) were selected among values below the float64 resolution (several steps reach the floor; the choice among them is noise): BW-FISTA K=3730, BW-FISTA K=7247, BW-FISTA K=13803, BW-FISTA K=26709, BW-FISTA K=51680, BW-FISTA K=100000.

## 8. Figures

Hue and line style = method (BW-FISTA blue solid, FB-GVI orange dashed); lightness = batch size; grey dotted = guarantees. Markers: means over the held-out seeds; whiskers: interquartile range. PDFs next to the PNGs.

**gap_tuned_det** — last-iterate gap with the tuned step, against the horizon

![gap_tuned_det](figures/gap_tuned_det.png)

**w2sq_tuned_det** — last-iterate $W_2^2$ with the tuned step

![w2sq_tuned_det](figures/w2sq_tuned_det.png)

**gap_theory_det** — last-iterate gap with the theory step, and the guarantees at that step

![gap_theory_det](figures/gap_theory_det.png)

**steps_det** — selected (filled) and prescribed (hollow) steps

![steps_det](figures/steps_det.png)

**bound_ratio_det** — measured / guaranteed at the theory step (below 1: the guarantee holds)

![bound_ratio_det](figures/bound_ratio_det.png)
