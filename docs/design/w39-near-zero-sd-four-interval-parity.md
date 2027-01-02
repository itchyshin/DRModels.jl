# Near-zero random-intercept SD in ten Gaussian groups

Both ordinary profiles include zero. The calibrated grid includes zero only
when the true SD is zero. Two fixed data sets cannot establish coverage.

| True group SD | ML estimate | Wald | Ordinary profile | Percentile | Calibrated grid |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.14851 | 0.05747 to 0.38378 | 0 to 0.32553 | 0 to 0.22033 | 0.05 to 0.35 |
| 0 | below 1e-8 | unavailable | 0 to 0.16032 | 0 to 0.15347 | 0 to 0.15 |

## Reproduce the checks

Run `julia --project=. test/test_w39_numerical_parity_intervals.jl` after
instantiating the project. Seed 2096 supplies the same predictors and normal
draws for ten groups of ten. The conditional mean is `0.4 + 0.5x + b[g]`
and the residual SD is `exp(-0.7 + 0.2z)`. All limits concern the SD of
`b[g]` in response units. The four methods use ML at nominal 95% as in
[drmTMB #2095](https://github.com/itchyshin/drmTMB/issues/2095).

1. **Wald** uses the standard normal 97.5th percentile on log SD, then
   exponentiates both limits. The boundary fit lacks usable curvature.
2. **Ordinary profile** uses the 95th percentile of chi-square with one
   degree of freedom (3.841459) throughout, including the test at zero.
   Zero is the lower limit when the likelihood ratio stays below the cutoff.
3. **Percentile** takes Julia type 7 quantiles at 2.5% and 97.5% of 79
   refitted SDs. Seed 1970 draws fresh intercepts and residuals from the
   unrestricted fit. A boundary estimate contributes zero.
4. **Calibrated profile** refits the mean and log residual SD at each
   candidate. Seed 2018 supplies common normal draws across candidates.
   Each of the 79 responses per candidate gets both a free and a constrained
   fit. For `h` simulated likelihood ratios at least the observed value
   minus 1e-8 and `f` failures, the upper-tail probability lies between
   `(1+h)/80` and `(1+h+f)/80`. Reject if the upper bound is at most 0.05,
   accept if the lower exceeds 0.05, otherwise flag a gap. Each consecutive
   run of accepted grid points forms a separate component. Grid points run
   from 0 to 0.60 by 0.05 plus the fitted SD. No draws failed.

## Numerical evidence

At SDs 0, 0.05, 0.1, the fitted value and 0.3, the test compares log
likelihoods and differences to a dense Cholesky calculation within 1e-6.
It uses `V = diag(exp(2Wγ)) + s²ZZ′` and refits the mean by generalized
least squares. REML adds `[logdet(X′V⁻¹X) − 2 log(2π)]/2` to the negative
log likelihood. At the fitted SD the likelihood-ratio statistic
`2(ℓfree − ℓfixed)` must be within 1e-8 of zero. A value below −1e-8
at any candidate raises an error.

At zero, the test refits without a random intercept.
At positive SDs, `profile_curve` supplies the ML comparison.
On this branch the profile and raw gradient use ML even after a REML fit. The test checks
`loglik` at the REML optimum and uses a separate groupwise calculation
for constrained REML and its score. The dense reference uses finite
differences. The groupwise fit uses automatic differentiation.

Base R 4.6.2 and Julia 1.13.5 agreed on the 16 fixed-candidate values in
`R_LL` within 1e-6. The input was the Julia fixture in row order. For
each candidate, whiten `X` and `y` with `chol(V)`, use `qr.resid` for
the residuals and minimize over γ with `optim` (BFGS, start `c(-.7,0)`,
`fnscale=100`, `reltol=1e-14`, both finite difference steps 1e-5).

Part B checks the variance share and likelihood shifts when response
units triple (#1992), joint row reversal of two aligned margins (#1970)
and the effect of zero sampling variances on the #2018 fit. Base R
also supplies three upper-tail probabilities at 0.5 for its fresh grid.
These checks leave coupled tree fits, rejection of mismatched rows,
the explicit `rule=:drmtmb` and the R bridge unverified.
