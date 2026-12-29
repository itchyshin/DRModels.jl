# `sd()` formulas on `(1 | id) + (0 + x | id)` for LogNormal and TruncatedNegBinomial2

## 1. Goal
Port Routes 3 and 4 of drmTMB #2230 (merge commit a16ca173): coefficient-specific `sd(id, coef(.))`
formulas beside an independent intercept and slope on one group. Routes 1 and 2 belong to another lane.

## 2. Implemented
- `_drm_pair_sd_laplace` in `src/indep_slopes_laplace.jl`: non-centred, one 2x2 inner solve per group,
  closed-form row derivatives, drmTMB's soft clamp (-12, 12, margin 3) on the log SDs and log sigma.
- LogNormal: exact marginal likelihood. TruncatedNegBinomial2: Laplace with the observed Hessian.
- Where an observed 2x2 block is not positive definite the expected one is used. If that happens at the
  estimates, the group is marked in `fit.scales[:cond_inner_fisher]`, a warning is given and the fit is
  reported as not converged. The objective returns 1e18, never NaN, at an impossible point.

## 3a. Decisions and Rejected Alternatives
- The Gaussian route on log(y) already took two SD formulas, but builds an n x n covariance. The
  2800-row R fixture is out of practical reach there, so the pair uses the 2x2 route.
- Two formulas with `sigma ~ x` (LogNormal) stay on the Gaussian route, unchanged.
- `nAGQ > 1` is refused for the NB2 pair: this shape has one integrator, drmTMB's.
- LogNormal keeps the coefficient names of the Gaussian route (`id x: w`); NB2 uses `id:x: w`.
- Assumption: refusals that are stricter than R (section 10) are acceptable for this slice.

## 4. Files Touched
`src/indep_slopes_laplace.jl`, `src/lognormal.jl`, `src/negbinomial.jl`,
`test/test_drm2230_lognormal_uncorr_sd.jl`, `test/test_drm2230_truncnb2_uncorr_sd.jl`,
`test/fixtures/drm2230_uncorr_sd/`, `news/drm2230-uncorrelated-slope-sd.md`, this file and its
`check-log.d` row.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-28-drm2230-uncorr-slope-sd.md`.

## 6. Tests of the Tests
Two deliberate breaks were run on Totoro; each run stopped at the first failing test set. Using expected
weights fails 14 of 18 assertions in the NB2 parity set. Dropping the log-determinant fails 7 of 10 in the LogNormal parity set.
On the fixture, expected weights move the NB2 log-likelihood by 0.24.

## 7a. Issue Ledger
Refs itchyshin/drmTMB#2230. Nothing closed.

## 8. Consistency Audit
R was run on every refusal in the task. It refuses: a bare `sd(id)`, an SD predictor that varies within a
group, labels, a random effect on `sigma`, REML, `miss_control(response = "include")`, duplicate or
unmatched targets, a rank-deficient SD design; and, for NB2, any third term, a second group, `hu`, and
`offset()`. The Julia routes refuse all of these.

## 9. What Did Not Go Smoothly
- The brief expected R to refuse a slope variable that is constant within every group. It does so only for
  the correlated block. On this independent route R fits it, and so does this port.
- The brief put the expected-weight offset at about 1e-3. It is 0.24 here.

## 10. Known Residuals
- Stricter than R: drmTMB also fits `sigma ~ x`, prior weights, two slopes without an intercept, and drops
  rows with a missing response by default. For LogNormal it also fits a third term, a second group and
  `offset()`. The Julia routes refuse these with one SD formula.
- `predict_parameters`, `ranef`, and a fresh-draw `simulate` do not work on this shape. `predict_parameters` and
  `simulate` were seen to refuse the same Gamma model too. A NB2 bootstrap runs with the existing warning that it
  reuses the fitted random effects.
- `docs/src/capabilities.md` was left alone to avoid a conflict with the Routes 1 and 2 lane.
- Interval coverage was not studied.

## 11. Team Learning
Probe R before mirroring a refusal, and measure an offset before quoting it.

## 12. Cross-Product Coverage
Covers: ML point fits, Wald covariance, conditional `fitted` and quantile residuals, `update`.
This change does NOT cover: REML, weights, missing responses, the R bridge, correlated blocks, hurdle models.
