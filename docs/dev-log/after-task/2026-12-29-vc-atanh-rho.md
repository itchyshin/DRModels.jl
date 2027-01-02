# `vc()` reads each correlation on the scale the fit stored

Refs #2102.

## Goal
Poisson and NegBinomial2 `(1 + x | g)` fits with `sd(g, coef(...)) ~ 1` formulas reported a wrong
intercept-slope covariance. Correct it, and settle the refusal on `(1 | g) + (0 + x | g)`.

## What changed
- `_corr_theta_decode` read every `:recov` entry beside constant SD blocks as a Gaussian Cholesky
  parameter. `_corr_block_factor` now chooses the scale from the coefficient names: `theta(...)`,
  `g:atanh_rho`, or `g:atanh_partial_rho_*`. An unknown name keeps the refusal.
- `_indep_constant_sd_decode` recognises independent terms whose SD formulas are all
  intercept-only. `vc`, `re_sd` and `coef(fit, :sd)` use it.

## Found beside it, same cause
- Binomial blocks with constant SD formulas (q = 2 and q = 3) also had wrong covariances.
- Binomial `(1 + x | g)` with an SD formula on one coefficient stopped in `drm()` with an
  `InexactError`. It fits now; `vc` and `re_sd` refuse it.

## Choices
- `g:atanh_rho` is decoded as `0.999999 * tanh(eta)`, as in `_split_logsd_decode`. The Binomial and
  two-field routes use plain `tanh`, at most 1e-6 away.
- `convergence_status` reads `re_sd`, so the newly readable SDs are now checked against its small-SD
  boundary, as they are in the model without the formulas.

## Evidence
See `docs/dev-log/check-log.d/2026-12-29-vc-atanh-rho.md`. The data are the simulation of the issue,
stored in `test/fixtures/vc_atanh_rho_2102/`; both published log-likelihoods are reproduced.

## Not done
- The drmTMB values are those tabulated in the issue. R was not rerun.
- Structured blocks (`animal`, `relmat`, `phylo`, `spatial`) with constant SD formulas are still
  refused, as is the Binomial block with one SD formula.
- The refusal message suggests `coef(fit, :sd)`, which does not exist for NegBinomial2 fits with a
  covariate in an SD formula. Not touched.
- The full suite and the docs build were not run.
