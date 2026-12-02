# vi_bench — logistic, exact oracle

Preset `full`, config digest `ebb2de0c2400`, constants `manuscript`, master seed 0. Run 2026-11-29 23:50:59 → 2026-11-30 00:02:08 (668 s). Command: `python -m vi_bench run --preset full --jobs 16 --split --force --problem logistic --feature-scale 0.0281 --oracle det --out results/logistic_det_full`. Report built 2026-11-30 00:02:09. Raw rows: `tuning.csv`, `selection.csv`, `eval.csv`, `summary.csv`, `checks.csv`; constants and theory steps: `problem.json`.

## 1. Setting

**(b) Convex-only case: Bayesian logistic regression with a flat (Lebesgue) prior.** $V(x) = -\sum_{i=1}^n \log p(y_i\mid\phi_i, x)$, $p(1\mid\phi,x)=\sigma(\langle\phi,x\rangle)$, on $\mathbb R^{10}$ with $n = 20$ points generated as in Diao et al. (data seed 0); the features are scaled so that $\nabla^2 V \preceq 0.25\,I$, and $\alpha = 0$. Feature 10 is drawn with standard deviation 0.0281 instead of 1, before that scaling and before the labels. Locally the problem is strongly convex: the Bures–Wasserstein Hessian of $\mathcal F$ at $\mu^\star$ has spectrum $[2.50e-05, 0.225]$, so $\kappa_{\mathrm{loc}} = L/\lambda_{\min} = 9.99e+03$. Non-separability is certified by two linear programs (Gordan margin 0.0229 ≥ 1.00e-03), so $\pi$ is a probability measure and the Gaussian VI optimum $\mu^\star$ exists; it is computed to fixed-point residuals 3.08e-15 (mean) and 4.78e-15 (covariance). Expectations along the runs use 64-panel Gauss–Legendre rules of order 16 on the one-dimensional marginals $\langle\phi_i, X\rangle$; the gap is evaluated by paired differences against $\mu^\star$ (accurate far below $10^{-14}$). The theory checks use Monte Carlo means over the held-out seeds (3-standard-error rule).

$\mathcal F(\mu) = \mathbb E_\mu[V] - \mathrm{Ent}(\mu)$ over Gaussians $\mu = N(b, AA^\top)$, $\mu_0 = N(0, 1^2 I)$.

| quantity | value |
|---|---|
| dimension $d$ | 10 |
| smoothness $L$ | 0.25 |
| strong convexity $\alpha$ | 0 |
| $\kappa = L/\alpha$ | ∞ |
| $\kappa_{\mathrm{loc}} = L/\lambda_{\min}$ (BW Hessian at $\mu^\star$) | 9.99e+03 |
| $R^2 = \|T_0 - T^\star\|^2 = W_2^2(\mu_0,\mu^\star)$ | 4.36e+04 |
| $\mathrm{tr}\,\Sigma^\star$ | 3.57e+04 |
| $\lambda_{\max}(\Sigma^\star)$, $\lambda_{\min}(\Sigma^\star)$ | 3.52e+04, 8.7 |
| $\zeta(T_0) = \|A_0\|_F$ | 3.16 |
| $\mathcal F(\mu_0) - \mathcal F^\star$ | 18.2 |

**Oracle.** Exact: $\mathbb E_{\mu}[\nabla V]$ and $\mathbb E_\mu[\nabla^2 V]$ at the current (extrapolated) point.

## 2. Methods

* **BW-FISTA** (W-FISTA on the Bures–Wasserstein lift): forward step on the potential energy at the extrapolated point, backward (proximal) step on the negative entropy, extrapolation with the Chambolle–Pock weights that cover the convex and the strongly convex case at once: $q = \alpha h$ with $\alpha = 0$ (the problem's modulus), $t_0 = 0$, $t_{k+1} = \tfrac12\big(1 - q t_k^2 + \sqrt{(1 - q t_k^2)^2 + 4t_k^2}\big)$, $\beta_k = \frac{t_k - 1}{t_{k+1}}\cdot\frac{1 - q t_{k+1}}{1 - q}$. For $q = 0$ these are Beck–Teboulle's weights. Here $\alpha = 0$, so the convex weights are used.
* **FB-GVI** (Diao, Balasubramanian, Chewi & Salim, ICML 2023): the same forward step at the current iterate followed by the JKO step of the entropy, no momentum.

## 3. Protocol (fresh runs, last iterate)

* Horizons $K \in \{10, 19, 37, 72, 139, 268, 518, 1000, 1930, 3730, 7247, 13803, 26709, 51680, 100000\}$. **Every reported number comes from a fresh run of exactly $K$ iterations started at $\mu_0$**; no horizon reuses the prefix of a longer run, and only the last iterate $\mu_K$ is reported (the guarantees are last-iterate guarantees; the one exception, Diao et al.'s best-iterate Thm 5.7, is labelled).
* **Tuned step.** Grid $hL \in [1.00e-08, 1]$, 65 log-spaced values. Each value is run once; the step with the smallest **mean** last-iterate gap is selected (a diverged run counts as $+\infty$).
* **Theory step.** BW-FISTA: Thm A ($h = 1/L$) with the exact oracle, otherwise the minimiser of Thm B's bound at horizon $K$ over its admissible steps. FB-GVI: $\eta = 1/L$ with the exact oracle (Diao Thm 5.2/5.4), otherwise the minimiser of Diao Thm 5.7 (convex; best iterate) or 5.8 (strongly convex) in the form their proofs establish, with the batch-$m$ variance (our extension).
* **Evaluation.** With the exact oracle the runs are deterministic: the tuned and theory steps are rerun once.
* **Theory checks.** Every guarantee whose step conditions hold at the evaluated $(K, h)$ is compared with the measured quantity: exact expectations on the quadratic, deterministic values with the exact oracle, otherwise the Monte Carlo mean (`pass` if mean ≤ bound, `inconclusive` if only mean − 3 se ≤ bound, `VIOLATION` otherwise). Diao et al.'s best-iterate bound is compared with the minimum over 40 log-spaced iterations, which is at least the minimum over all iterations, so a pass is conclusive.

## 4. Results

Simulated gaps are the values of the float64 runs. `†` marks a value below 1.00e-20, i.e. float64 rounding noise (long runs plateau at 1e-29..1e-25). `BW/FB` is the ratio of the simulated means (< 1: BW-FISTA better; `tie†` when both are below the resolution).

### 4.1 Tuned step

| K | BW-FISTA $hL$ | BW-FISTA gap | FB-GVI $hL$ | FB-GVI gap | BW/FB |
|---|---|---|---|---|---|
| 10 | 1 (grid max) | 3 | 1 (grid max) | 4.05 | 0.7405 |
| 19 | 1 (grid max) | 1.75 | 1 (grid max) | 3.18 | 0.5509 |
| 37 | 1 (grid max) | 1.05 | 1 (grid max) | 2.38 | 0.44 |
| 72 | 1 (grid max) | 0.484 | 1 (grid max) | 1.77 | 0.2742 |
| 139 | 1 (grid max) | 0.11 | 1 (grid max) | 1.34 | 0.08206 |
| 268 | 1 (grid max) | 0.0125 | 1 (grid max) | 1.02 | 0.01223 |
| 518 | 0.75 | 1.16e-03 | 1 (grid max) | 0.724 | 1.606e-03 |
| 1000 | 1 (grid max) | 1.19e-04 | 1 (grid max) | 0.463 | 2.563e-04 |
| 1930 | 1 (grid max) | 1.29e-06 | 1 (grid max) | 0.251 | 5.121e-06 |
| 3730 | 0.75 | 2.75e-07 | 1 (grid max) | 0.107 | 2.573e-06 |
| 7247 | 1 (grid max) | 9.47e-08 | 1 (grid max) | 0.0321 | 2.947e-06 |
| 13803 | 1 (grid max) | 1.40e-08 | 1 (grid max) | 6.31e-03 | 2.222e-06 |
| 26709 | 1 (grid max) | 2.05e-10 | 1 (grid max) | 4.35e-04 | 4.718e-07 |
| 51680 | 1 (grid max) | 8.07e-12 | 1 (grid max) | 2.91e-06 | 2.777e-06 |
| 100000 | 1 (grid max) | 5.81e-15 | 1 (grid max) | 1.82e-10 | 3.189e-05 |

### 4.2 Theory step

| K | BW-FISTA $hL$ | BW-FISTA gap | FB-GVI $hL$ | FB-GVI gap | BW/FB | notes |
|---|---|---|---|---|---|---|
| 10 | 1 | 3 | 1 | 4.05 | 0.7405 |  |
| 19 | 1 | 1.75 | 1 | 3.18 | 0.5509 |  |
| 37 | 1 | 1.05 | 1 | 2.38 | 0.44 |  |
| 72 | 1 | 0.484 | 1 | 1.77 | 0.2742 |  |
| 139 | 1 | 0.11 | 1 | 1.34 | 0.08206 |  |
| 268 | 1 | 0.0125 | 1 | 1.02 | 0.01223 |  |
| 518 | 1 | 2.50e-03 | 1 | 0.724 | 3.451e-03 |  |
| 1000 | 1 | 1.19e-04 | 1 | 0.463 | 2.563e-04 |  |
| 1930 | 1 | 1.29e-06 | 1 | 0.251 | 5.121e-06 |  |
| 3730 | 1 | 3.52e-06 | 1 | 0.107 | 3.292e-05 |  |
| 7247 | 1 | 9.47e-08 | 1 | 0.0321 | 2.947e-06 |  |
| 13803 | 1 | 1.40e-08 | 1 | 6.31e-03 | 2.222e-06 |  |
| 26709 | 1 | 2.05e-10 | 1 | 4.35e-04 | 4.718e-07 |  |
| 51680 | 1 | 8.07e-12 | 1 | 2.91e-06 | 2.777e-06 |  |
| 100000 | 1 | 5.81e-15 | 1 | 1.82e-10 | 3.189e-05 |  |

### 4.4 Rates

Least-squares slopes of $\log(\text{gap})$ against $\log K$, on the held-out means (values below 1.00e-20, float64 rounding noise, are excluded). References: exact oracle, convex: $-2$ (Thm A, BW-FISTA) and $-1$ (Diao Thm 5.2, FB-GVI); stochastic, convex: $-1/2$ for both guarantees at their theory steps; stochastic, strongly convex: $\approx -1$ (up to logarithms) for both.

| regime | method | slope, all K (points) | slope, K ≥ 1000 (points) | slope of the guarantee |
|---|---|---|---|---|
| tuned | BW-FISTA | -3.5 (15) | -4.52 (8) |  |
| tuned | FB-GVI | -1.8 (15) | -4.1 (8) |  |
| theory | BW-FISTA | -3.48 (15) | -4.66 (8) | -1.99 [gap] |
| theory | FB-GVI | -1.8 (15) | -4.1 (8) | -1 [gap] |

### 4.5 Step selection

A selected step at the **lower** edge means the grid is too narrow (extend `--gamma-min`); the **upper** edge is $h = 1/L$, the largest step any of the guarantees allows, so it is reported but expected with the exact oracle. `held-out / tuning` > 1 measures the optimism of selecting on the tuning seeds. `†`: the selected step's tuning statistic is below 1.00e-20, so the selection is a choice among rounding-noise values (every such step reaches the float floor).

| method | K | selected $hL$ | grid edge | tuning mean | held-out mean | held-out / tuning | seconds |
|---|---|---|---|---|---|---|---|
| BW-FISTA | 10 | 1 | upper | 3 | 3 | 1 | 0.298 |
| BW-FISTA | 19 | 1 | upper | 1.75 | 1.75 | 1 | 0.452 |
| BW-FISTA | 37 | 1 | upper | 1.05 | 1.05 | 1 | 0.945 |
| BW-FISTA | 72 | 1 | upper | 0.484 | 0.484 | 1 | 1.96 |
| BW-FISTA | 139 | 1 | upper | 0.11 | 0.11 | 1 | 2.9 |
| BW-FISTA | 268 | 1 | upper | 0.0125 | 0.0125 | 1 | 6.23 |
| BW-FISTA | 518 | 0.75 |  | 1.16e-03 | 1.16e-03 | 1 | 10.8 |
| BW-FISTA | 1000 | 1 | upper | 1.19e-04 | 1.19e-04 | 1 | 19.4 |
| BW-FISTA | 1930 | 1 | upper | 1.29e-06 | 1.29e-06 | 1 | 38.9 |
| BW-FISTA | 3730 | 0.75 |  | 2.75e-07 | 2.75e-07 | 1 | 71.8 |
| BW-FISTA | 7247 | 1 | upper | 9.47e-08 | 9.47e-08 | 1 | 206 |
| BW-FISTA | 13803 | 1 | upper | 1.40e-08 | 1.40e-08 | 1 | 392 |
| BW-FISTA | 26709 | 1 | upper | 2.05e-10 | 2.05e-10 | 1 | 652 |
| BW-FISTA | 51680 | 1 | upper | 8.07e-12 | 8.07e-12 | 1 | 1.33e+03 |
| BW-FISTA | 100000 | 1 | upper | 5.81e-15 | 5.81e-15 | 1 | 2.36e+03 |
| FB-GVI | 10 | 1 | upper | 4.05 | 4.05 | 1 | 0.291 |
| FB-GVI | 19 | 1 | upper | 3.18 | 3.18 | 1 | 0.474 |
| FB-GVI | 37 | 1 | upper | 2.38 | 2.38 | 1 | 0.904 |
| FB-GVI | 72 | 1 | upper | 1.77 | 1.77 | 1 | 1.75 |
| FB-GVI | 139 | 1 | upper | 1.34 | 1.34 | 1 | 2.81 |
| FB-GVI | 268 | 1 | upper | 1.02 | 1.02 | 1 | 5.32 |
| FB-GVI | 518 | 1 | upper | 0.724 | 0.724 | 1 | 10.3 |
| FB-GVI | 1000 | 1 | upper | 0.463 | 0.463 | 1 | 20.7 |
| FB-GVI | 1930 | 1 | upper | 0.251 | 0.251 | 1 | 34.5 |
| FB-GVI | 3730 | 1 | upper | 0.107 | 0.107 | 1 | 79.7 |
| FB-GVI | 7247 | 1 | upper | 0.0321 | 0.0321 | 1 | 210 |
| FB-GVI | 13803 | 1 | upper | 6.31e-03 | 6.31e-03 | 1 | 397 |
| FB-GVI | 26709 | 1 | upper | 4.35e-04 | 4.35e-04 | 1 | 653 |
| FB-GVI | 51680 | 1 | upper | 2.91e-06 | 2.91e-06 | 1 | 1.31e+03 |
| FB-GVI | 100000 | 1 | upper | 1.82e-10 | 1.82e-10 | 1 | 2.4e+03 |

**Quadrature.** The rule was refined in 0 of 30 tasks (largest marginal standard deviation 3.55, largest rule 64 panels).

## 5. Theory checks

60 checks: **60 pass, 0 inconclusive, 0 unresolved, 0 violations.** `ratio` = measured / guaranteed (exact expectation on the quadratic: a float64 recursion on the errors, with no floor and a relative precision of about $K\cdot 10^{-15}$ for FB-GVI and $K^2\cdot 10^{-16}$ for BW-FISTA; deterministic value with the exact oracle; Monte Carlo mean otherwise). `unresolved`: a deterministic float64 value above a bound that lies below 1.00e-20, where float64 cannot decide. A check exists only where the statement's step conditions hold at the evaluated step; tuned steps above a theorem's cap are not covered by it.

| method | regime | quantity | statement | checks | pass | inconcl. / unres. | violation | max ratio (at) | median ratio |
|---|---|---|---|---|---|---|---|---|---|
| BW-FISTA | theory | F(μ_K) − F* | Thm A | 15 | 15 | 0 | 0 | 0.0296 (K=72) | 1.37e-03 |
| BW-FISTA | tuned | F(μ_K) − F* | Thm A | 15 | 15 | 0 | 0 | 0.0296 (K=72) | 1.37e-03 |
| FB-GVI | theory | F(μ_K) − F* | Diao Thm 5.2 | 15 | 15 | 0 | 0 | 0.0891 (K=1930) | 0.0234 |
| FB-GVI | tuned | F(μ_K) − F* | Diao Thm 5.2 | 15 | 15 | 0 | 0 | 0.0891 (K=1930) | 0.0234 |

## 7. Findings (extracted automatically)

* No theory check is violated: 60/60 pass.
* BW-FISTA, theory step, F(μ_K) − F* vs Thm A: measured/guaranteed in [6.67e-10, 0.0296] — conservative by a factor 33.8 or more.
* FB-GVI, theory step, F(μ_K) − F* vs Diao Thm 5.2: measured/guaranteed in [3.35e-09, 0.0891] — conservative by a factor 11.2 or more.
* BW-FISTA, theory step: the Thm A guarantee on F(μ_K) − F* is (near-)vacuous — at least 99% of its value at $\mu_0$ (18.2) — in 3/15 cells.
* BW-FISTA, tuned step: the Thm A guarantee on F(μ_K) − F* is (near-)vacuous — at least 99% of its value at $\mu_0$ (18.2) — in 3/15 cells.
* FB-GVI, theory step: the Diao Thm 5.2 guarantee on F(μ_K) − F* is (near-)vacuous — at least 99% of its value at $\mu_0$ (18.2) — in 6/15 cells.
* FB-GVI, tuned step: the Diao Thm 5.2 guarantee on F(μ_K) − F* is (near-)vacuous — at least 99% of its value at $\mu_0$ (18.2) — in 6/15 cells.
* Tuned steps: BW-FISTA has the smaller mean last-iterate gap in 15/15 cells.
* Largest BW-FISTA advantage (tuned): gap ratio 4.72e-07 at K=26709.
* Log-log slopes of the tuned gap over the upper half of the horizons: BW-FISTA -4.52; FB-GVI -4.1.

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
