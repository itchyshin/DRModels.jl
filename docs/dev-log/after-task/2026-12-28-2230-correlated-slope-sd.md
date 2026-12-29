# Correlated `(1 + x | id)` for ZeroOneBeta and Gamma, with SD formulas (itchyshin/drmTMB#2230)

## 1. Goal
Port Routes 1 and 2 of itchyshin/drmTMB#2230: one ordinary correlated intercept and slope on the mean of
`ZeroOneBeta()` and `Gamma()`, with or without an SD formula per coefficient, on drmTMB's objective.
Routes 3 and 4 (LogNormal and truncated NB2) belong to a separate lane.

## 2. Implemented
- `src/correlated_slope_laplace.jl`: a non-centred 2 x 2 Laplace core shared by both families. It uses
  observed weights, `rho = 0.99999999 * tanh(eta_cor)`, drmTMB's soft clamp on modelled log SDs and a
  closed-form determinant. A group whose observed curvature is not positive definite uses Fisher weights
  and is flagged.
- `fit.scales` gains `:eta_cor_mu`, `:rho_mu_re` and `:inner_status` (0 observed curvature, 1 Fisher
  weights, 2 group search failed).
- `re_sd`, `vc`, `fitted`, `residuals`, `predict_parameters`, `update` and the parametric bootstrap work.
- Refused by name: covariance labels, more than one slope, a second random or structured effect, a random
  effect on another parameter, REML, missing responses, a slope constant within every group, an SD
  predictor that varies within a group, offsets, `tree`/`K`/`A`/`coords`.

## 3a. Decisions and Rejected Alternatives
- Plain Gamma `(1 + x | g)` keeps adaptive quadrature as its default. `marginal = :Laplace` selects the new
  route. Changing the default would have changed existing results.
- ZeroOneBeta had no route for this block, so `:LA` and `:Laplace` both give the Laplace fit.
- `vc` read the correlation of an intercept-only pair of SD formulas as `theta / sqrt(1 + theta^2)`. For
  these fits the parameter is `atanh(rho)`, so `vc` now uses the recorded `:rho_mu_re`.
- Assumption made without asking: the committed R numbers come from drmTMB at the #2230 merge (a16ca173),
  since no release contains the feature. No drmTMB source is committed.

## 4. Files Touched
- New: `src/correlated_slope_laplace.jl`, `test/drm2230_helpers.jl`,
  `test/test_drm2230_zeroonebeta_correlated_slope.jl`, `test/test_drm2230_gamma_correlated_slope_sd.jl`,
  `test/fixtures/drm2230/`, `news/2230-correlated-slope-sd.md`, this report and its check-log entry.
- Code: `src/DRModels.jl`, `src/gamma.jl`, `src/zeroonebeta.jl`, `src/gaussian_core.jl`, `src/inference.jl`.
- Comments only: `src/twofield_sd_laplace.jl`, `src/ordinary_q2_sd.jl`.
- Tests that pinned the old Gamma refusals: `test/test_gamma_nb2_twofield_sd.jl`, `test/test_ordinary_laplace.jl`.
- Docs: `docs/src/capabilities.md`, `docs/src/drmtmb-parity.md`.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-28-2230-correlated-slope-sd.md`.

## 6. Tests of the Tests
Setting rho to 0, or flipping its sign, moves both the Laplace value and the joint density at fixed `u` by
more than 1e-3, against a tolerance of 1e-8. Fisher weights in place of observed ones miss the R value by
more than 1e-4. The guard test builds a group whose observed Hessian has a negative determinant.

## 7a. Issue Ledger
- Fixed: `vc` on two intercept-only SD formulas for the new Gamma fits (section 3a).
- Found, not fixed (outside this task): `vc` has the same fault on existing Poisson and NegBinomial2 fits
  with `sd(g, coef(intercept)) ~ 1` and `sd(g, coef(x)) ~ 1`. On one simulated data set each, the
  covariance came out as 0.204 and 0.200, against 0.221 and 0.214 from the same model without SD formulas.
  The estimates and log-likelihood are not affected.

## 8. Consistency Audit
Comments and docs that said drmTMB refuses this Gamma block were corrected. The bare `sd(g)` refusal on the
block stays.

## 9. What Did Not Go Smoothly
The first inner search compared rounding errors in its step halving and gave up near the mode. It now takes
the full Newton step once the predicted decrease is below what the objective can resolve.

## 10. Known Residuals
- `ranef` is refused for these fits, as on other Laplace blocks; `residuals(type = :pearson)` is not
  available for ZeroOneBeta.
- `weights` and `DRMControl(maxit, start, multi_start)` are refused.
- Recovery uses one simulated data set per family, so it does not establish bias or interval coverage.
- On the 8-group ZeroOneBeta data with both SD formulas the correlation runs to its bound in both engines,
  and R reports non-convergence there. Only the log-likelihood is compared.
- The full test suite and the docs build were not run.

## 11. Team Learning
Test a Laplace port against drmTMB away from the optimum too. Agreement at the optimum alone can hide a
wrong parameter order.

## 12. Cross-Product Coverage
Covers: Gamma (log mean) and ZeroOneBeta (logit mean), one slope, ML, complete responses.
This does NOT cover: other families, REML, two or more slopes, crossed or structured effects beside the block,
random effects on `sigma`, `zoi` or `coi`, missing responses, the R bridge.
