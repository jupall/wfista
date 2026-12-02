# vi_bench — logistic, stochastic oracle

Preset `full`, config digest `a3bd4e75f755`, constants `manuscript`, master seed 0. Run 2026-11-30 00:02:11 → 2026-11-30 01:51:18 (6.55e+03 s). Command: `python -m vi_bench run --preset full --jobs 16 --split --force --problem logistic --feature-scale 0.0281 --oracle stoch --out results/logistic_stoch_full`. Report built 2026-11-30 01:51:24. Raw rows: `tuning.csv`, `selection.csv`, `eval.csv`, `summary.csv`, `checks.csv`; constants and theory steps: `problem.json`.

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

**Oracle.** Hessian Monte Carlo with batch $m$: $\hat p = \frac1m\sum_j \nabla V(X_j)$, $\hat M = \frac1m\sum_j\nabla^2 V(X_j)$, $X_j = b + A\xi_j$, $\xi_j\sim N(0,I)$ i.i.d.; both methods receive the same oracle at the point where they query it, and the same draws $\xi$ (common random numbers). Constants of the stochastic oracle, variance $\le \sigma^2\zeta(T)^2$ (manuscript constants: $\sigma^2 = 2L^2/m$, $\zeta(T) = \|A\|_F$):

| m | σ² | σ̄² = 2σ²[(ζ(T₀) + R)² + R²] |
|---|---|---|
| 1 | 0.125 | 2.21e+04 |
| 10 | 0.0125 | 2.21e+03 |
| 100 | 1.25e-03 | 221 |
| 1000 | 1.25e-04 | 22.1 |

## 2. Methods

* **BW-FISTA** (W-FISTA on the Bures–Wasserstein lift): forward step on the potential energy at the extrapolated point, backward (proximal) step on the negative entropy, extrapolation with the Chambolle–Pock weights that cover the convex and the strongly convex case at once: $q = \alpha h$ with $\alpha = 0$ (the problem's modulus), $t_0 = 0$, $t_{k+1} = \tfrac12\big(1 - q t_k^2 + \sqrt{(1 - q t_k^2)^2 + 4t_k^2}\big)$, $\beta_k = \frac{t_k - 1}{t_{k+1}}\cdot\frac{1 - q t_{k+1}}{1 - q}$. For $q = 0$ these are Beck–Teboulle's weights. Here $\alpha = 0$, so the convex weights are used.
* **FB-GVI** (Diao, Balasubramanian, Chewi & Salim, ICML 2023): the same forward step at the current iterate followed by the JKO step of the entropy, no momentum.

## 3. Protocol (fresh runs, last iterate)

* Horizons $K \in \{10, 19, 37, 72, 139, 268, 518, 1000, 1930, 3730, 7247, 13803, 26709, 51680, 100000\}$, batch sizes $m \in \{1, 10, 100, 1000\}$. **Every reported number comes from a fresh run of exactly $K$ iterations started at $\mu_0$**; no horizon reuses the prefix of a longer run, and only the last iterate $\mu_K$ is reported (the guarantees are last-iterate guarantees; the one exception, Diao et al.'s best-iterate Thm 5.7, is labelled).
* **Tuned step.** Grid $hL \in [1.00e-08, 1]$, 65 log-spaced values. Each value is run on 8 tuning seeds; the step with the smallest **mean** last-iterate gap is selected (a diverged run counts as $+\infty$).
* **Theory step.** BW-FISTA: Thm A ($h = 1/L$) with the exact oracle, otherwise the minimiser of Thm B's bound at horizon $K$ over its admissible steps. FB-GVI: $\eta = 1/L$ with the exact oracle (Diao Thm 5.2/5.4), otherwise the minimiser of Diao Thm 5.7 (convex; best iterate) or 5.8 (strongly convex) in the form their proofs establish, with the batch-$m$ variance (our extension).
* **Held-out evaluation.** Both steps are rerun on 16 fresh seeds whose noise streams are disjoint from tuning (and shared by both methods and regimes); reported are means, medians and interquartile ranges over these seeds.
* **Theory checks.** Every guarantee whose step conditions hold at the evaluated $(K, h)$ is compared with the measured quantity: exact expectations on the quadratic, deterministic values with the exact oracle, otherwise the Monte Carlo mean (`pass` if mean ≤ bound, `inconclusive` if only mean − 3 se ≤ bound, `VIOLATION` otherwise). Diao et al.'s best-iterate bound is compared with the minimum over 40 log-spaced iterations, which is at least the minimum over all iterations, so a pass is conclusive.

## 4. Results

Simulated gaps are means ± one standard error over the held-out seeds (median in brackets). `†` marks a value below 1.00e-20, i.e. float64 rounding noise (long runs plateau at 1e-29..1e-25). `BW/FB` is the ratio of the simulated means (< 1: BW-FISTA better; `tie†` when both are below the resolution). `paired` is the geometric-mean ratio over the shared held-out seeds, $10^{\bar d}$ with $d = \log_{10}(\text{gap}_{BW}/\text{gap}_{FB})$ (seeds where both are below the resolution are ties and dropped), and `*` marks $|\bar d| > 2\,\mathrm{se}$.

### 4.1 Tuned step

| m | K | BW-FISTA $hL$ | BW-FISTA gap | FB-GVI $hL$ | FB-GVI gap | BW/FB | paired |
|---|---|---|---|---|---|---|---|
| 1 | 10 | 0.75 | 4.51 ± 0.2 [4.27] | 1 (grid max) | 4.82 ± 0.14 [4.67] | 0.9368 | 0.9305* |
| 1 | 19 | 0.562 | 3.36 ± 0.11 [3.38] | 1 (grid max) | 3.86 ± 0.099 [3.75] | 0.87 | 0.8675* |
| 1 | 37 | 0.316 | 2.91 ± 0.21 [2.74] | 1 (grid max) | 3.25 ± 0.14 [3.15] | 0.8964 | 0.8821* |
| 1 | 72 | 0.1 | 2.3 ± 0.074 [2.3] | 1 (grid max) | 2.54 ± 0.12 [2.4] | 0.9063 | 0.9136 |
| 1 | 139 | 0.0422 | 2.15 ± 0.076 [2.16] | 0.75 | 1.96 ± 0.052 [1.94] | 1.095 | 1.091 |
| 1 | 268 | 0.0178 | 1.73 ± 0.038 [1.67] | 0.562 | 1.71 ± 0.046 [1.62] | 1.012 | 1.014 |
| 1 | 518 | 0.01 | 1.4 ± 0.04 [1.42] | 0.562 | 1.37 ± 0.043 [1.33] | 1.017 | 1.018 |
| 1 | 1000 | 0.00316 | 1.16 ± 0.051 [1.13] | 0.562 | 1.09 ± 0.054 [0.999] | 1.058 | 1.059 |
| 1 | 1930 | 0.00133 | 0.87 ± 0.035 [0.863] | 0.422 | 0.846 ± 0.032 [0.854] | 1.028 | 1.028 |
| 1 | 3730 | 0.00075 | 0.605 ± 0.036 [0.567] | 0.422 | 0.599 ± 0.025 [0.592] | 1.01 | 1.001 |
| 1 | 7247 | 0.000316 | 0.434 ± 0.02 [0.422] | 0.422 | 0.373 ± 0.025 [0.337] | 1.162 | 1.178* |
| 1 | 13803 | 0.000133 | 0.348 ± 0.012 [0.356] | 0.178 | 0.319 ± 0.013 [0.309] | 1.092 | 1.094 |
| 1 | 26709 | 3.16e-05 | 0.228 ± 6.6e-03 [0.225] | 0.237 | 0.215 ± 0.02 [0.203] | 1.061 | 1.125 |
| 1 | 51680 | 1e-05 | 0.144 ± 4.5e-03 [0.149] | 0.133 | 0.129 ± 0.011 [0.108] | 1.117 | 1.164 |
| 1 | 100000 | 4.22e-06 | 0.0903 ± 3.7e-03 [0.0905] | 0.075 | 0.0885 ± 7.1e-03 [0.0752] | 1.02 | 1.055 |
| 10 | 10 | 1 (grid max) | 3.15 ± 0.022 [3.15] | 1 (grid max) | 4.14 ± 0.014 [4.14] | 0.7615 | 0.7613* |
| 10 | 19 | 1 (grid max) | 1.91 ± 0.016 [1.9] | 1 (grid max) | 3.26 ± 0.013 [3.25] | 0.5851 | 0.5849* |
| 10 | 37 | 1 (grid max) | 1.26 ± 0.023 [1.24] | 1 (grid max) | 2.47 ± 0.016 [2.47] | 0.5122 | 0.5111* |
| 10 | 72 | 1 (grid max) | 0.724 ± 0.028 [0.656] | 1 (grid max) | 1.83 ± 0.011 [1.83] | 0.3947 | 0.3907* |
| 10 | 139 | 1 (grid max) | 0.372 ± 0.026 [0.344] | 1 (grid max) | 1.4 ± 7.2e-03 [1.39] | 0.2656 | 0.2566* |
| 10 | 268 | 0.316 | 0.335 ± 0.019 [0.337] | 1 (grid max) | 1.08 ± 6.2e-03 [1.08] | 0.3107 | 0.3034* |
| 10 | 518 | 0.133 | 0.281 ± 0.017 [0.276] | 1 (grid max) | 0.805 ± 0.013 [0.788] | 0.3493 | 0.3405* |
| 10 | 1000 | 0.0316 | 0.222 ± 0.013 [0.225] | 1 (grid max) | 0.534 ± 9.2e-03 [0.521] | 0.4144 | 0.4045* |
| 10 | 1930 | 0.0133 | 0.161 ± 0.01 [0.161] | 1 (grid max) | 0.309 ± 4.7e-03 [0.306] | 0.5219 | 0.5081* |
| 10 | 3730 | 0.00237 | 0.128 ± 4.7e-03 [0.123] | 1 (grid max) | 0.163 ± 6.2e-03 [0.156] | 0.7852 | 0.7851* |
| 10 | 7247 | 0.001 | 0.0934 ± 4.7e-03 [0.0881] | 1 (grid max) | 0.118 ± 7.3e-03 [0.112] | 0.792 | 0.8016* |
| 10 | 13803 | 0.000316 | 0.0673 ± 3.5e-03 [0.0648] | 0.562 | 0.0708 ± 5.5e-03 [0.063] | 0.9505 | 0.9747 |
| 10 | 26709 | 0.0001 | 0.0531 ± 3.2e-03 [0.0523] | 0.422 | 0.0372 ± 3.2e-03 [0.0341] | 1.428 | 1.472* |
| 10 | 51680 | 3.16e-05 | 0.0329 ± 1.5e-03 [0.0331] | 0.237 | 0.0254 ± 2.1e-03 [0.0234] | 1.295 | 1.326* |
| 10 | 100000 | 1e-05 | 0.0217 ± 5.5e-04 [0.0222] | 0.178 | 0.0161 ± 1.4e-03 [0.0139] | 1.348 | 1.413* |
| 100 | 10 | 1 (grid max) | 3.01 ± 2.5e-03 [3.01] | 1 (grid max) | 4.06 ± 1.5e-03 [4.06] | 0.7424 | 0.7424* |
| 100 | 19 | 1 (grid max) | 1.77 ± 3.1e-03 [1.76] | 1 (grid max) | 3.18 ± 1.9e-03 [3.18] | 0.555 | 0.555* |
| 100 | 37 | 1 (grid max) | 1.07 ± 1.5e-03 [1.07] | 1 (grid max) | 2.39 ± 1.9e-03 [2.39] | 0.4464 | 0.4464* |
| 100 | 72 | 1 (grid max) | 0.504 ± 1.4e-03 [0.505] | 1 (grid max) | 1.77 ± 9.5e-04 [1.77] | 0.2846 | 0.2846* |
| 100 | 139 | 1 (grid max) | 0.137 ± 2.3e-03 [0.135] | 1 (grid max) | 1.35 ± 1.1e-03 [1.35] | 0.1015 | 0.1013* |
| 100 | 268 | 1 (grid max) | 0.0408 ± 2.4e-03 [0.039] | 1 (grid max) | 1.02 ± 5.7e-04 [1.02] | 0.0398 | 0.03879* |
| 100 | 518 | 0.562 | 0.0286 ± 2.1e-03 [0.0278] | 1 (grid max) | 0.732 ± 9.9e-04 [0.732] | 0.03904 | 0.03756* |
| 100 | 1000 | 0.178 | 0.0274 ± 2.7e-03 [0.0254] | 1 (grid max) | 0.471 ± 1.3e-03 [0.47] | 0.05806 | 0.05389* |
| 100 | 1930 | 0.0422 | 0.0237 ± 1.4e-03 [0.0234] | 1 (grid max) | 0.259 ± 1.1e-03 [0.259] | 0.09155 | 0.08887* |
| 100 | 3730 | 0.0133 | 0.0201 ± 7.8e-04 [0.0208] | 1 (grid max) | 0.112 ± 5.8e-04 [0.111] | 0.1784 | 0.1761* |
| 100 | 7247 | 0.00316 | 0.0142 ± 5.9e-04 [0.014] | 1 (grid max) | 0.0398 ± 9.0e-04 [0.0392] | 0.3561 | 0.3528* |
| 100 | 13803 | 0.00075 | 0.0112 ± 4.6e-04 [0.0109] | 1 (grid max) | 0.0143 ± 7.3e-04 [0.0136] | 0.7865 | 0.7921* |
| 100 | 26709 | 0.000237 | 7.47e-03 ± 2.9e-04 [7.19e-03] | 0.75 | 6.09e-03 ± 3.3e-04 [6.36e-03] | 1.226 | 1.24* |
| 100 | 51680 | 5.62e-05 | 5.37e-03 ± 2.6e-04 [4.99e-03] | 0.422 | 3.93e-03 ± 3.2e-04 [3.51e-03] | 1.365 | 1.401* |
| 100 | 100000 | 1.78e-05 | 3.24e-03 ± 1.5e-04 [3.01e-03] | 0.316 | 2.18e-03 ± 2.1e-04 [2.44e-03] | 1.485 | 1.59* |
| 1000 | 10 | 1 (grid max) | 3 ± 1.2e-03 [3] | 1 (grid max) | 4.05 ± 7.1e-04 [4.04] | 0.7407 | 0.7407* |
| 1000 | 19 | 1 (grid max) | 1.75 ± 4.6e-04 [1.75] | 1 (grid max) | 3.18 ± 4.3e-04 [3.18] | 0.5511 | 0.5511* |
| 1000 | 37 | 1 (grid max) | 1.05 ± 3.6e-04 [1.05] | 1 (grid max) | 2.39 ± 5.8e-04 [2.39] | 0.4405 | 0.4405* |
| 1000 | 72 | 1 (grid max) | 0.486 ± 2.6e-04 [0.486] | 1 (grid max) | 1.77 ± 4.2e-04 [1.77] | 0.2753 | 0.2753* |
| 1000 | 139 | 1 (grid max) | 0.113 ± 2.9e-04 [0.112] | 1 (grid max) | 1.34 ± 1.2e-04 [1.34] | 0.08374 | 0.08373* |
| 1000 | 268 | 1 (grid max) | 0.0148 ± 1.6e-04 [0.0147] | 1 (grid max) | 1.02 ± 7.2e-05 [1.02] | 0.01458 | 0.01456* |
| 1000 | 518 | 0.75 | 4.19e-03 ± 2.9e-04 [4.31e-03] | 1 (grid max) | 0.725 ± 1.1e-04 [0.725] | 5.779e-03 | 5.570e-03* |
| 1000 | 1000 | 0.422 | 3.08e-03 ± 2.9e-04 [2.74e-03] | 1 (grid max) | 0.464 ± 6.9e-05 [0.464] | 6.646e-03 | 6.221e-03* |
| 1000 | 1930 | 0.237 | 2.87e-03 ± 2.2e-04 [3.05e-03] | 1 (grid max) | 0.252 ± 5.4e-05 [0.252] | 0.01141 | 0.01086* |
| 1000 | 3730 | 0.0133 | 2.96e-03 ± 1.0e-04 [3.01e-03] | 1 (grid max) | 0.107 ± 7.4e-05 [0.107] | 0.02751 | 0.02724* |
| 1000 | 7247 | 0.00316 | 2.17e-03 ± 8.2e-05 [2.13e-03] | 1 (grid max) | 0.0328 ± 4.8e-05 [0.0328] | 0.06634 | 0.06565* |
| 1000 | 13803 | 0.00237 | 1.85e-03 ± 1.0e-04 [1.83e-03] | 1 (grid max) | 7.09e-03 ± 1.1e-04 [6.98e-03] | 0.2612 | 0.2554* |
| 1000 | 26709 | 0.000237 | 1.39e-03 ± 2.9e-05 [1.36e-03] | 1 (grid max) | 1.14e-03 ± 1.0e-04 [1.09e-03] | 1.216 | 1.277* |
| 1000 | 51680 | 0.000178 | 9.65e-04 ± 3.1e-05 [9.46e-04] | 0.75 | 6.65e-04 ± 9.2e-05 [6.11e-04] | 1.453 | 1.644* |
| 1000 | 100000 | 4.22e-05 | 6.18e-04 ± 2.5e-05 [6.01e-04] | 0.422 | 3.32e-04 ± 6.3e-05 [3.03e-04] | 1.86 | 2.193* |

### 4.2 Theory step

| m | K | BW-FISTA $hL$ | BW-FISTA gap | FB-GVI $hL$ | FB-GVI gap | BW/FB | paired | notes |
|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 0.0112 | 13.6 ± 8.7e-03 [13.6] | 0.000715 | 17.9 ± 2.9e-04 [17.9] | 0.7604 | 0.7604* |  |
| 1 | 19 | 0.00427 | 13.1 ± 0.01 [13.1] | 0.000537 | 17.8 ± 4.1e-04 [17.8] | 0.7377 | 0.7377* |  |
| 1 | 37 | 0.00157 | 12.4 ± 5.6e-03 [12.4] | 0.000392 | 17.7 ± 3.3e-04 [17.7] | 0.704 | 0.704* |  |
| 1 | 72 | 0.000579 | 11.6 ± 6.8e-03 [11.6] | 0.000284 | 17.5 ± 2.8e-04 [17.5] | 0.661 | 0.661* |  |
| 1 | 139 | 0.000216 | 10.6 ± 5.9e-03 [10.6] | 0.000206 | 17.2 ± 3.0e-04 [17.2] | 0.6132 | 0.6132* |  |
| 1 | 268 | 8.06e-05 | 9.55 ± 4.7e-03 [9.55] | 0.000148 | 16.9 ± 2.5e-04 [16.9] | 0.5642 | 0.5642* |  |
| 1 | 518 | 3e-05 | 8.51 ± 5.5e-03 [8.51] | 0.000107 | 16.5 ± 4.6e-04 [16.5] | 0.5149 | 0.5149* |  |
| 1 | 1000 | 1.12e-05 | 7.53 ± 3.9e-03 [7.53] | 7.7e-05 | 16 ± 3.0e-04 [16] | 0.4696 | 0.4696* |  |
| 1 | 1930 | 4.17e-06 | 6.62 ± 2.0e-03 [6.61] | 5.55e-05 | 15.4 ± 2.7e-04 [15.4] | 0.4287 | 0.4287* |  |
| 1 | 3730 | 1.55e-06 | 5.8 ± 1.8e-03 [5.8] | 3.99e-05 | 14.7 ± 3.2e-04 [14.7] | 0.3943 | 0.3943* |  |
| 1 | 7247 | 5.73e-07 | 5.11 ± 1.7e-03 [5.11] | 2.86e-05 | 13.9 ± 3.8e-04 [13.9] | 0.3678 | 0.3678* |  |
| 1 | 13803 | 2.18e-07 | 4.56 ± 6.5e-04 [4.56] | 2.07e-05 | 13 ± 2.7e-04 [13] | 0.3505 | 0.3505* |  |
| 1 | 26709 | 8.1e-08 | 4.09 ± 4.1e-04 [4.09] | 1.49e-05 | 12 ± 3.5e-04 [12] | 0.3403 | 0.3403* |  |
| 1 | 51680 | 3.01e-08 | 3.68 ± 3.4e-04 [3.68] | 1.07e-05 | 11 ± 2.3e-04 [11] | 0.335 | 0.335* |  |
| 1 | 100000 | 1.12e-08 | 3.29 ± 4.0e-04 [3.29] | 7.71e-06 | 9.96 ± 3.5e-04 [9.96] | 0.3303 | 0.3303* |  |
| 10 | 10 | 0.0354 | 10.1 ± 7.8e-03 [10.1] | 0.00226 | 17.4 ± 2.9e-04 [17.4] | 0.5787 | 0.5787* |  |
| 10 | 19 | 0.0135 | 9.46 ± 7.7e-03 [9.46] | 0.0017 | 17.1 ± 3.3e-04 [17.1] | 0.552 | 0.552* |  |
| 10 | 37 | 0.00497 | 8.69 ± 5.8e-03 [8.69] | 0.00124 | 16.8 ± 3.6e-04 [16.8] | 0.5179 | 0.5179* |  |
| 10 | 72 | 0.00183 | 7.82 ± 3.9e-03 [7.82] | 0.000898 | 16.3 ± 3.6e-04 [16.3] | 0.4794 | 0.4794* |  |
| 10 | 139 | 0.000682 | 6.95 ± 4.0e-03 [6.95] | 0.00065 | 15.8 ± 4.7e-04 [15.8] | 0.441 | 0.441* |  |
| 10 | 268 | 0.000255 | 6.14 ± 2.4e-03 [6.14] | 0.000469 | 15.1 ± 3.9e-04 [15.1] | 0.407 | 0.407* |  |
| 10 | 518 | 9.48e-05 | 5.42 ± 1.3e-03 [5.42] | 0.000338 | 14.3 ± 3.7e-04 [14.3] | 0.3784 | 0.3784* |  |
| 10 | 1000 | 3.54e-05 | 4.81 ± 8.5e-04 [4.81] | 0.000244 | 13.5 ± 2.8e-04 [13.5] | 0.3572 | 0.3572* |  |
| 10 | 1930 | 1.32e-05 | 4.3 ± 4.7e-04 [4.3] | 0.000175 | 12.5 ± 4.3e-04 [12.5] | 0.344 | 0.344* |  |
| 10 | 3730 | 4.91e-06 | 3.88 ± 2.1e-04 [3.88] | 0.000126 | 11.5 ± 3.4e-04 [11.5] | 0.337 | 0.337* |  |
| 10 | 7247 | 1.81e-06 | 3.48 ± 3.1e-04 [3.48] | 9.05e-05 | 10.5 ± 2.9e-04 [10.5] | 0.3327 | 0.3327* |  |
| 10 | 13803 | 6.89e-07 | 3.09 ± 3.0e-04 [3.09] | 6.56e-05 | 9.46 ± 1.9e-04 [9.46] | 0.3268 | 0.3268* |  |
| 10 | 26709 | 2.56e-07 | 2.68 ± 1.7e-04 [2.68] | 4.72e-05 | 8.46 ± 1.8e-04 [8.46] | 0.3168 | 0.3168* |  |
| 10 | 51680 | 9.52e-08 | 2.29 ± 1.1e-04 [2.29] | 3.39e-05 | 7.51 ± 1.7e-04 [7.51] | 0.3043 | 0.3043* |  |
| 10 | 100000 | 3.54e-08 | 1.94 ± 1.1e-04 [1.94] | 2.44e-05 | 6.64 ± 1.3e-04 [6.64] | 0.2918 | 0.2918* |  |
| 100 | 10 | 0.112 | 6.63 ± 2.9e-03 [6.63] | 0.00715 | 16.2 ± 2.2e-04 [16.2] | 0.4101 | 0.4101* |  |
| 100 | 19 | 0.0427 | 6.14 ± 3.1e-03 [6.14] | 0.00537 | 15.5 ± 3.2e-04 [15.5] | 0.3948 | 0.3948* |  |
| 100 | 37 | 0.0157 | 5.56 ± 2.1e-03 [5.56] | 0.00392 | 14.8 ± 3.4e-04 [14.8] | 0.3763 | 0.3763* |  |
| 100 | 72 | 0.00579 | 4.99 ± 1.3e-03 [4.99] | 0.00284 | 13.9 ± 3.8e-04 [13.9] | 0.3583 | 0.3583* |  |
| 100 | 139 | 0.00216 | 4.49 ± 9.7e-04 [4.49] | 0.00206 | 13 ± 3.6e-04 [13] | 0.3452 | 0.3452* |  |
| 100 | 268 | 0.000806 | 4.06 ± 3.4e-04 [4.06] | 0.00148 | 12 ± 4.2e-04 [12] | 0.3374 | 0.3374* |  |
| 100 | 518 | 0.0003 | 3.67 ± 2.0e-04 [3.67] | 0.00107 | 11 ± 2.3e-04 [11] | 0.3332 | 0.3332* |  |
| 100 | 1000 | 0.000112 | 3.28 ± 3.6e-04 [3.28] | 0.00077 | 9.96 ± 2.0e-04 [9.96] | 0.3292 | 0.3292* |  |
| 100 | 1930 | 4.17e-05 | 2.88 ± 2.3e-04 [2.88] | 0.000555 | 8.95 ± 2.4e-04 [8.95] | 0.3215 | 0.3215* |  |
| 100 | 3730 | 1.55e-05 | 2.47 ± 1.8e-04 [2.47] | 0.000399 | 7.97 ± 1.8e-04 [7.97] | 0.3102 | 0.3102* |  |
| 100 | 7247 | 5.73e-06 | 2.1 ± 1.6e-04 [2.1] | 0.000286 | 7.05 ± 1.6e-04 [7.05] | 0.2976 | 0.2976* |  |
| 100 | 13803 | 2.18e-06 | 1.79 ± 9.9e-05 [1.79] | 0.000207 | 6.25 ± 9.9e-05 [6.25] | 0.2859 | 0.2859* |  |
| 100 | 26709 | 8.1e-07 | 1.53 ± 3.4e-05 [1.53] | 0.000149 | 5.53 ± 6.0e-05 [5.53] | 0.2763 | 0.2763* |  |
| 100 | 51680 | 3.01e-07 | 1.34 ± 1.5e-05 [1.34] | 0.000107 | 4.91 ± 4.4e-05 [4.91] | 0.273 | 0.273* |  |
| 100 | 100000 | 1.12e-07 | 1.19 ± 1.7e-05 [1.19] | 7.71e-05 | 4.37 ± 2.4e-05 [4.37] | 0.2726 | 0.2726* |  |
| 1000 | 10 | 0.354 | 4.35 ± 7.0e-04 [4.35] | 0.0226 | 13.7 ± 2.9e-04 [13.7] | 0.317 | 0.317* |  |
| 1000 | 19 | 0.135 | 4.06 ± 4.2e-04 [4.06] | 0.017 | 12.7 ± 2.6e-04 [12.7] | 0.3198 | 0.3198* |  |
| 1000 | 37 | 0.0497 | 3.73 ± 3.3e-04 [3.73] | 0.0124 | 11.6 ± 2.5e-04 [11.6] | 0.3217 | 0.3217* |  |
| 1000 | 72 | 0.0183 | 3.39 ± 3.6e-04 [3.39] | 0.00898 | 10.5 ± 2.4e-04 [10.5] | 0.3225 | 0.3225* |  |
| 1000 | 139 | 0.00682 | 3.03 ± 2.4e-04 [3.03] | 0.0065 | 9.47 ± 2.0e-04 [9.47] | 0.3201 | 0.3201* |  |
| 1000 | 268 | 0.00255 | 2.65 ± 2.1e-04 [2.65] | 0.00469 | 8.46 ± 1.3e-04 [8.46] | 0.3126 | 0.3126* |  |
| 1000 | 518 | 0.000948 | 2.27 ± 1.3e-04 [2.27] | 0.00338 | 7.51 ± 1.2e-04 [7.51] | 0.302 | 0.302* |  |
| 1000 | 1000 | 0.000354 | 1.93 ± 7.2e-05 [1.93] | 0.00244 | 6.65 ± 1.0e-04 [6.65] | 0.2905 | 0.2905* |  |
| 1000 | 1930 | 0.000132 | 1.64 ± 5.6e-05 [1.64] | 0.00175 | 5.88 ± 5.0e-05 [5.88] | 0.2799 | 0.2799* |  |
| 1000 | 3730 | 4.91e-05 | 1.42 ± 2.0e-05 [1.42] | 0.00126 | 5.21 ± 7.2e-05 [5.21] | 0.2736 | 0.2736* |  |
| 1000 | 7247 | 1.81e-05 | 1.26 ± 1.6e-05 [1.26] | 0.000905 | 4.63 ± 2.8e-05 [4.63] | 0.2728 | 0.2728* |  |
| 1000 | 13803 | 6.89e-06 | 1.12 ± 1.9e-05 [1.12] | 0.000656 | 4.13 ± 1.9e-05 [4.13] | 0.2712 | 0.2712* |  |
| 1000 | 26709 | 2.56e-06 | 0.969 ± 1.4e-05 [0.969] | 0.000472 | 3.68 ± 1.4e-05 [3.68] | 0.2634 | 0.2634* |  |
| 1000 | 51680 | 9.52e-07 | 0.809 ± 7.2e-06 [0.809] | 0.000339 | 3.25 ± 8.1e-06 [3.25] | 0.2487 | 0.2487* |  |
| 1000 | 100000 | 3.54e-07 | 0.662 ± 2.2e-06 [0.662] | 0.000244 | 2.85 ± 1.0e-05 [2.85] | 0.2324 | 0.2324* |  |

### 4.3 Equal oracle budget (tuned step)

For every budget $mK$ reached by at least two batch sizes, the best configuration of each method by last-iterate gap (mean over the held-out seeds).

| oracle calls $mK$ | best BW-FISTA | best FB-GVI | winner |
|---|---|---|---|
| 1000 | 1.16 (m=1, K=1000) | 1.09 (m=1, K=1000) | FB-GVI |
| 10000 | 0.222 (m=10, K=1000) | 0.534 (m=10, K=1000) | BW-FISTA |
| 100000 | 0.0274 (m=100, K=1000) | 0.0885 (m=1, K=100000) | BW-FISTA |
| 1000000 | 3.08e-03 (m=1000, K=1000) | 0.0161 (m=10, K=100000) | BW-FISTA |

### 4.4 Rates

Least-squares slopes of $\log(\text{gap})$ against $\log K$, on the held-out means (values below 1.00e-20, float64 rounding noise, are excluded). References: exact oracle, convex: $-2$ (Thm A, BW-FISTA) and $-1$ (Diao Thm 5.2, FB-GVI); stochastic, convex: $-1/2$ for both guarantees at their theory steps; stochastic, strongly convex: $\approx -1$ (up to logarithms) for both.

| regime | method | m | slope, all K (points) | slope, K ≥ 1000 (points) | slope of the guarantee |
|---|---|---|---|---|---|
| tuned | BW-FISTA | 1 | -0.401 (15) | -0.543 (8) |  |
| tuned | BW-FISTA | 10 | -0.495 (15) | -0.492 (8) |  |
| tuned | BW-FISTA | 100 | -0.711 (15) | -0.463 (8) |  |
| tuned | BW-FISTA | 1000 | -0.951 (15) | -0.346 (8) |  |
| tuned | FB-GVI | 1 | -0.422 (15) | -0.548 (8) |  |
| tuned | FB-GVI | 10 | -0.619 (15) | -0.76 (8) |  |
| tuned | FB-GVI | 100 | -0.857 (15) | -1.24 (8) |  |
| tuned | FB-GVI | 1000 | -1.05 (15) | -1.73 (8) |  |
| theory | BW-FISTA | 1 | -0.164 (15) | -0.179 (8) | -0.49 [gap] |
| theory | BW-FISTA | 10 | -0.178 (15) | -0.195 (8) | -0.49 [gap] |
| theory | BW-FISTA | 100 | -0.191 (15) | -0.226 (8) | -0.49 [gap] |
| theory | BW-FISTA | 1000 | -0.207 (15) | -0.223 (8) | -0.49 [gap] |
| theory | FB-GVI | 1 | -0.0603 (15) | -0.103 (8) | -0.504 [min_gap] |
| theory | FB-GVI | 10 | -0.104 (15) | -0.154 (8) | -0.504 [min_gap] |
| theory | FB-GVI | 100 | -0.147 (15) | -0.181 (8) | -0.504 [min_gap] |
| theory | FB-GVI | 1000 | -0.174 (15) | -0.182 (8) | -0.504 [min_gap] |

### 4.5 Step selection

A selected step at the **lower** edge means the grid is too narrow (extend `--gamma-min`); the **upper** edge is $h = 1/L$, the largest step any of the guarantees allows, so it is reported but expected with the exact oracle. `held-out / tuning` > 1 measures the optimism of selecting on the tuning seeds. `†`: the selected step's tuning statistic is below 1.00e-20, so the selection is a choice among rounding-noise values (every such step reaches the float floor).

| method | m | K | selected $hL$ | grid edge | tuning mean | held-out mean | held-out / tuning | seconds |
|---|---|---|---|---|---|---|---|---|
| BW-FISTA | 1 | 10 | 0.75 |  | 4.56 | 4.51 | 0.989 | 0.469 |
| BW-FISTA | 1 | 19 | 0.562 |  | 3.81 | 3.36 | 0.882 | 0.562 |
| BW-FISTA | 1 | 37 | 0.316 |  | 2.78 | 2.91 | 1.05 | 0.525 |
| BW-FISTA | 1 | 72 | 0.1 |  | 2.58 | 2.3 | 0.892 | 1.02 |
| BW-FISTA | 1 | 139 | 0.0422 |  | 1.87 | 2.15 | 1.15 | 1.25 |
| BW-FISTA | 1 | 268 | 0.0178 |  | 1.7 | 1.73 | 1.02 | 2.34 |
| BW-FISTA | 1 | 518 | 0.01 |  | 1.34 | 1.4 | 1.04 | 4.56 |
| BW-FISTA | 1 | 1000 | 0.00316 |  | 1.07 | 1.16 | 1.08 | 9.07 |
| BW-FISTA | 1 | 1930 | 0.00133 |  | 0.83 | 0.87 | 1.05 | 44.2 |
| BW-FISTA | 1 | 3730 | 0.00075 |  | 0.599 | 0.605 | 1.01 | 171 |
| BW-FISTA | 1 | 7247 | 0.000316 |  | 0.434 | 0.434 | 0.999 | 196 |
| BW-FISTA | 1 | 13803 | 0.000133 |  | 0.341 | 0.348 | 1.02 | 236 |
| BW-FISTA | 1 | 26709 | 3.16e-05 |  | 0.207 | 0.228 | 1.1 | 301 |
| BW-FISTA | 1 | 51680 | 1e-05 |  | 0.141 | 0.144 | 1.03 | 412 |
| BW-FISTA | 1 | 100000 | 4.22e-06 |  | 0.0922 | 0.0903 | 0.979 | 709 |
| BW-FISTA | 10 | 10 | 1 | upper | 3.1 | 3.15 | 1.02 | 0.378 |
| BW-FISTA | 10 | 19 | 1 | upper | 1.91 | 1.91 | 1 | 0.541 |
| BW-FISTA | 10 | 37 | 1 | upper | 1.28 | 1.26 | 0.985 | 0.774 |
| BW-FISTA | 10 | 72 | 1 | upper | 0.768 | 0.724 | 0.943 | 1.05 |
| BW-FISTA | 10 | 139 | 1 | upper | 0.31 | 0.372 | 1.2 | 1.62 |
| BW-FISTA | 10 | 268 | 0.316 |  | 0.332 | 0.335 | 1.01 | 2.87 |
| BW-FISTA | 10 | 518 | 0.133 |  | 0.224 | 0.281 | 1.26 | 5.09 |
| BW-FISTA | 10 | 1000 | 0.0316 |  | 0.194 | 0.222 | 1.14 | 9.77 |
| BW-FISTA | 10 | 1930 | 0.0133 |  | 0.169 | 0.161 | 0.953 | 14.3 |
| BW-FISTA | 10 | 3730 | 0.00237 |  | 0.133 | 0.128 | 0.962 | 35.2 |
| BW-FISTA | 10 | 7247 | 0.001 |  | 0.09 | 0.0934 | 1.04 | 68.3 |
| BW-FISTA | 10 | 13803 | 0.000316 |  | 0.0661 | 0.0673 | 1.02 | 99.7 |
| BW-FISTA | 10 | 26709 | 0.0001 |  | 0.049 | 0.0531 | 1.08 | 236 |
| BW-FISTA | 10 | 51680 | 3.16e-05 |  | 0.031 | 0.0329 | 1.06 | 452 |
| BW-FISTA | 10 | 100000 | 1e-05 |  | 0.0217 | 0.0217 | 1 | 901 |
| BW-FISTA | 100 | 10 | 1 | upper | 3.01 | 3.01 | 1 | 0.618 |
| BW-FISTA | 100 | 19 | 1 | upper | 1.77 | 1.77 | 1 | 0.801 |
| BW-FISTA | 100 | 37 | 1 | upper | 1.07 | 1.07 | 0.997 | 1.26 |
| BW-FISTA | 100 | 72 | 1 | upper | 0.506 | 0.504 | 0.996 | 2.07 |
| BW-FISTA | 100 | 139 | 1 | upper | 0.135 | 0.137 | 1.01 | 3.67 |
| BW-FISTA | 100 | 268 | 1 | upper | 0.0415 | 0.0408 | 0.983 | 6.95 |
| BW-FISTA | 100 | 518 | 0.562 |  | 0.0303 | 0.0286 | 0.945 | 10.6 |
| BW-FISTA | 100 | 1000 | 0.178 |  | 0.0258 | 0.0274 | 1.06 | 25 |
| BW-FISTA | 100 | 1930 | 0.0422 |  | 0.0218 | 0.0237 | 1.09 | 50.7 |
| BW-FISTA | 100 | 3730 | 0.0133 |  | 0.0173 | 0.0201 | 1.16 | 96.9 |
| BW-FISTA | 100 | 7247 | 0.00316 |  | 0.0164 | 0.0142 | 0.864 | 153 |
| BW-FISTA | 100 | 13803 | 0.00075 |  | 0.0111 | 0.0112 | 1.01 | 372 |
| BW-FISTA | 100 | 26709 | 0.000237 |  | 7.87e-03 | 7.47e-03 | 0.949 | 717 |
| BW-FISTA | 100 | 51680 | 5.62e-05 |  | 5.46e-03 | 5.37e-03 | 0.983 | 1.28e+03 |
| BW-FISTA | 100 | 100000 | 1.78e-05 |  | 3.26e-03 | 3.24e-03 | 0.995 | 2.54e+03 |
| BW-FISTA | 1000 | 10 | 1 | upper | 3 | 3 | 1 | 2.11 |
| BW-FISTA | 1000 | 19 | 1 | upper | 1.75 | 1.75 | 1 | 3.64 |
| BW-FISTA | 1000 | 37 | 1 | upper | 1.05 | 1.05 | 0.999 | 6.92 |
| BW-FISTA | 1000 | 72 | 1 | upper | 0.487 | 0.486 | 1 | 12.5 |
| BW-FISTA | 1000 | 139 | 1 | upper | 0.113 | 0.113 | 0.997 | 23.4 |
| BW-FISTA | 1000 | 268 | 1 | upper | 0.0152 | 0.0148 | 0.978 | 43.5 |
| BW-FISTA | 1000 | 518 | 0.75 |  | 3.70e-03 | 4.19e-03 | 1.13 | 86.8 |
| BW-FISTA | 1000 | 1000 | 0.422 |  | 2.82e-03 | 3.08e-03 | 1.09 | 165 |
| BW-FISTA | 1000 | 1930 | 0.237 |  | 2.76e-03 | 2.87e-03 | 1.04 | 319 |
| BW-FISTA | 1000 | 3730 | 0.0133 |  | 2.63e-03 | 2.96e-03 | 1.12 | 644 |
| BW-FISTA | 1000 | 7247 | 0.00316 |  | 2.04e-03 | 2.17e-03 | 1.07 | 1.24e+03 |
| BW-FISTA | 1000 | 13803 | 0.00237 |  | 1.71e-03 | 1.85e-03 | 1.08 | 2.39e+03 |
| BW-FISTA | 1000 | 26709 | 0.000237 |  | 1.33e-03 | 1.39e-03 | 1.05 | 3.79e+03 |
| BW-FISTA | 1000 | 51680 | 0.000178 |  | 9.82e-04 | 9.65e-04 | 0.983 | 1.01e+04 |
| BW-FISTA | 1000 | 100000 | 4.22e-05 |  | 7.68e-04 | 6.18e-04 | 0.805 | 1.99e+04 |
| FB-GVI | 1 | 10 | 1 | upper | 4.98 | 4.82 | 0.967 | 0.537 |
| FB-GVI | 1 | 19 | 1 | upper | 4.03 | 3.86 | 0.958 | 0.785 |
| FB-GVI | 1 | 37 | 1 | upper | 3.17 | 3.25 | 1.03 | 1.04 |
| FB-GVI | 1 | 72 | 1 | upper | 2.67 | 2.54 | 0.95 | 1.51 |
| FB-GVI | 1 | 139 | 0.75 |  | 2.01 | 1.96 | 0.977 | 2.17 |
| FB-GVI | 1 | 268 | 0.562 |  | 1.78 | 1.71 | 0.964 | 4.18 |
| FB-GVI | 1 | 518 | 0.562 |  | 1.41 | 1.37 | 0.974 | 6.92 |
| FB-GVI | 1 | 1000 | 0.562 |  | 1.04 | 1.09 | 1.06 | 12.3 |
| FB-GVI | 1 | 1930 | 0.422 |  | 0.81 | 0.846 | 1.05 | 22.6 |
| FB-GVI | 1 | 3730 | 0.422 |  | 0.655 | 0.599 | 0.914 | 41.3 |
| FB-GVI | 1 | 7247 | 0.422 |  | 0.383 | 0.373 | 0.975 | 79.2 |
| FB-GVI | 1 | 13803 | 0.178 |  | 0.342 | 0.319 | 0.932 | 134 |
| FB-GVI | 1 | 26709 | 0.237 |  | 0.179 | 0.215 | 1.2 | 257 |
| FB-GVI | 1 | 51680 | 0.133 |  | 0.112 | 0.129 | 1.16 | 424 |
| FB-GVI | 1 | 100000 | 0.075 |  | 0.081 | 0.0885 | 1.09 | 821 |
| FB-GVI | 10 | 10 | 1 | upper | 4.09 | 4.14 | 1.01 | 0.615 |
| FB-GVI | 10 | 19 | 1 | upper | 3.26 | 3.26 | 1 | 0.818 |
| FB-GVI | 10 | 37 | 1 | upper | 2.42 | 2.47 | 1.02 | 1.16 |
| FB-GVI | 10 | 72 | 1 | upper | 1.83 | 1.83 | 1 | 1.81 |
| FB-GVI | 10 | 139 | 1 | upper | 1.4 | 1.4 | 1 | 2.69 |
| FB-GVI | 10 | 268 | 1 | upper | 1.11 | 1.08 | 0.974 | 4.38 |
| FB-GVI | 10 | 518 | 1 | upper | 0.783 | 0.805 | 1.03 | 7.27 |
| FB-GVI | 10 | 1000 | 1 | upper | 0.522 | 0.534 | 1.02 | 12.7 |
| FB-GVI | 10 | 1930 | 1 | upper | 0.334 | 0.309 | 0.926 | 25.2 |
| FB-GVI | 10 | 3730 | 1 | upper | 0.192 | 0.163 | 0.851 | 38.7 |
| FB-GVI | 10 | 7247 | 1 | upper | 0.12 | 0.118 | 0.985 | 90.2 |
| FB-GVI | 10 | 13803 | 0.562 |  | 0.0729 | 0.0708 | 0.971 | 138 |
| FB-GVI | 10 | 26709 | 0.422 |  | 0.0416 | 0.0372 | 0.894 | 313 |
| FB-GVI | 10 | 51680 | 0.237 |  | 0.028 | 0.0254 | 0.908 | 558 |
| FB-GVI | 10 | 100000 | 0.178 |  | 0.0178 | 0.0161 | 0.903 | 1.12e+03 |
| FB-GVI | 100 | 10 | 1 | upper | 4.05 | 4.06 | 1 | 0.864 |
| FB-GVI | 100 | 19 | 1 | upper | 3.18 | 3.18 | 1 | 1.17 |
| FB-GVI | 100 | 37 | 1 | upper | 2.39 | 2.39 | 1 | 1.94 |
| FB-GVI | 100 | 72 | 1 | upper | 1.77 | 1.77 | 0.999 | 2.85 |
| FB-GVI | 100 | 139 | 1 | upper | 1.35 | 1.35 | 1 | 4.8 |
| FB-GVI | 100 | 268 | 1 | upper | 1.02 | 1.02 | 1 | 8.27 |
| FB-GVI | 100 | 518 | 1 | upper | 0.731 | 0.732 | 1 | 12.3 |
| FB-GVI | 100 | 1000 | 1 | upper | 0.47 | 0.471 | 1 | 28.1 |
| FB-GVI | 100 | 1930 | 1 | upper | 0.258 | 0.259 | 1.01 | 55.4 |
| FB-GVI | 100 | 3730 | 1 | upper | 0.115 | 0.112 | 0.98 | 109 |
| FB-GVI | 100 | 7247 | 1 | upper | 0.0407 | 0.0398 | 0.976 | 214 |
| FB-GVI | 100 | 13803 | 1 | upper | 0.0139 | 0.0143 | 1.03 | 419 |
| FB-GVI | 100 | 26709 | 0.75 |  | 8.89e-03 | 6.09e-03 | 0.686 | 801 |
| FB-GVI | 100 | 51680 | 0.422 |  | 4.17e-03 | 3.93e-03 | 0.943 | 1.47e+03 |
| FB-GVI | 100 | 100000 | 0.316 |  | 2.22e-03 | 2.18e-03 | 0.983 | 2.82e+03 |
| FB-GVI | 1000 | 10 | 1 | upper | 4.05 | 4.05 | 1 | 2.31 |
| FB-GVI | 1000 | 19 | 1 | upper | 3.18 | 3.18 | 1 | 4.08 |
| FB-GVI | 1000 | 37 | 1 | upper | 2.39 | 2.39 | 1 | 7.63 |
| FB-GVI | 1000 | 72 | 1 | upper | 1.77 | 1.77 | 1 | 12.2 |
| FB-GVI | 1000 | 139 | 1 | upper | 1.34 | 1.34 | 1 | 24.1 |
| FB-GVI | 1000 | 268 | 1 | upper | 1.02 | 1.02 | 1 | 45.7 |
| FB-GVI | 1000 | 518 | 1 | upper | 0.725 | 0.725 | 1 | 87.3 |
| FB-GVI | 1000 | 1000 | 1 | upper | 0.464 | 0.464 | 1 | 164 |
| FB-GVI | 1000 | 1930 | 1 | upper | 0.252 | 0.252 | 0.999 | 333 |
| FB-GVI | 1000 | 3730 | 1 | upper | 0.107 | 0.107 | 1 | 673 |
| FB-GVI | 1000 | 7247 | 1 | upper | 0.0329 | 0.0328 | 0.997 | 1.28e+03 |
| FB-GVI | 1000 | 13803 | 1 | upper | 7.21e-03 | 7.09e-03 | 0.983 | 2.34e+03 |
| FB-GVI | 1000 | 26709 | 1 | upper | 1.02e-03 | 1.14e-03 | 1.12 | 4.07e+03 |
| FB-GVI | 1000 | 51680 | 0.75 |  | 5.40e-04 | 6.65e-04 | 1.23 | 1.03e+04 |
| FB-GVI | 1000 | 100000 | 0.422 |  | 2.77e-04 | 3.32e-04 | 1.2 | 2.09e+04 |

**Quadrature.** The rule was refined in 9 of 120 tasks (largest marginal standard deviation 1.23e+08, largest rule 52428 panels). In 6 task(s) a run outgrew the largest rule allowed (52428 panels, reach 8.74e+03): BW-FISTA m=1 K=3730 (sd 2.54e+06), BW-FISTA m=1 K=7247 (sd 2.50e+07), BW-FISTA m=1 K=13803 (sd 4.78e+07), BW-FISTA m=1 K=26709 (sd 9.11e+07), BW-FISTA m=1 K=51680 (sd 1.23e+08), BW-FISTA m=1 K=100000 (sd 5.23e+07). A rule used beyond its reach only smears the unit-width kink of the softplus; measured gap errors stay below $10^{-6}$ relative up to 1000 times the reach.

## 5. Theory checks

133 checks: **133 pass, 0 inconclusive, 0 unresolved, 0 violations.** `ratio` = measured / guaranteed (exact expectation on the quadratic: a float64 recursion on the errors, with no floor and a relative precision of about $K\cdot 10^{-15}$ for FB-GVI and $K^2\cdot 10^{-16}$ for BW-FISTA; deterministic value with the exact oracle; Monte Carlo mean otherwise). `unresolved`: a deterministic float64 value above a bound that lies below 1.00e-20, where float64 cannot decide. A check exists only where the statement's step conditions hold at the evaluated step; tuned steps above a theorem's cap are not covered by it.

| method | regime | quantity | statement | checks | pass | inconcl. / unres. | violation | max ratio (at) | median ratio |
|---|---|---|---|---|---|---|---|---|---|
| BW-FISTA | theory | F(μ_K) − F* | Thm B (conference) | 60 | 60 | 0 | 0 | 0.0214 (m=1000, K=100000) | 2.29e-03 |
| FB-GVI | theory | min_k F(μ_k) − F* (best iterate) | Diao Thm 5.7 (proof form; best iterate) | 60 | 60 | 0 | 0 | 7.26e-03 (m=1000, K=100000) | 5.30e-04 |
| FB-GVI | tuned | min_k F(μ_k) − F* (best iterate) | Diao Thm 5.7 (proof form; best iterate) | 13 | 13 | 0 | 0 | 1.04e-24 (m=1000, K=100000) | 0 |

## 7. Findings (extracted automatically)

* No theory check is violated: 133/133 pass.
* BW-FISTA, theory step, F(μ_K) − F* vs Thm B (conference): measured/guaranteed in [1.62e-04, 0.0214] — conservative by a factor 46.7 or more.
* FB-GVI, theory step, min_k F(μ_k) − F* (best iterate) vs Diao Thm 5.7 (proof form; best iterate): measured/guaranteed in [1.36e-05, 7.26e-03] — conservative by a factor 138 or more.
* BW-FISTA, theory step: the Thm B (conference) guarantee on F(μ_K) − F* is (near-)vacuous — at least 99% of its value at $\mu_0$ (18.2) — in 60/60 cells.
* FB-GVI, theory step: the Diao Thm 5.7 (proof form; best iterate) guarantee on min_k F(μ_k) − F* (best iterate) is (near-)vacuous — at least 99% of its value at $\mu_0$ (18.2) — in 60/60 cells.
* FB-GVI, tuned step: the Diao Thm 5.7 (proof form; best iterate) guarantee on min_k F(μ_k) − F* (best iterate) is (near-)vacuous — at least 99% of its value at $\mu_0$ (18.2) — in 13/13 cells.
* FB-GVI, theory step: no progress in 10/60 cells — the prescribed step ($hL \le 2.26e-03$ there) is so small that the mean gap stays within 10% of $\mathcal F(\mu_0) - \mathcal F^\star = 18.2$.
* BW-FISTA, tuned step: a guarantee applies in 0/60 cells; in the others the selected step exceeds every applicable theorem's step cap.
* FB-GVI, tuned step: a guarantee applies in 13/60 cells; in the others the selected step exceeds every applicable theorem's step cap.
* Tuned steps: BW-FISTA has the smaller mean last-iterate gap in 40/60 cells; FB-GVI wins at (m=1, K=139), (m=1, K=268), (m=1, K=518), (m=1, K=1000), (m=1, K=1930), (m=1, K=3730), (m=1, K=7247), (m=1, K=13803), (m=1, K=26709), (m=1, K=51680), (m=1, K=100000), (m=10, K=26709), (m=10, K=51680), (m=10, K=100000), (m=100, K=26709), (m=100, K=51680), (m=100, K=100000), (m=1000, K=26709), (m=1000, K=51680), (m=1000, K=100000).
* Paired over the shared seeds, the difference is significant (2 se) in 38 cells in favour of BW-FISTA and 10 in favour of FB-GVI ((m=1, K=7247), (m=10, K=26709), (m=10, K=51680), (m=10, K=100000), (m=100, K=26709), (m=100, K=51680), (m=100, K=100000), (m=1000, K=26709), (m=1000, K=51680), (m=1000, K=100000)).
* Largest BW-FISTA advantage (tuned): gap ratio 5.78e-03 at (m=1000, K=518).
* At equal oracle budget $mK$ (best batch size per method), BW-FISTA wins 3/4 budgets.
* Log-log slopes of the tuned gap over the upper half of the horizons: BW-FISTA m=1 -0.543; BW-FISTA m=10 -0.492; BW-FISTA m=100 -0.463; BW-FISTA m=1000 -0.346; FB-GVI m=1 -0.548; FB-GVI m=10 -0.76; FB-GVI m=100 -1.24; FB-GVI m=1000 -1.73.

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
