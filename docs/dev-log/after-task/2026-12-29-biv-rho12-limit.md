# After-task: rho12 limit and iteration cap for residual bivariate Gaussian ML (Refs #2019)

## 1. Goal
Let Julia fit the nearly collinear bivariate Gaussian example of #2019 as drmTMB does, and return a
not-converged fit when the optimiser is stopped after one iteration.

## 2. Implemented
- `drm(bf(mu1 = ..., mu2 = ...), Gaussian(); rho12_guard = 0.999999)`: the limit in
  `rho12 = rho12_guard * tanh(eta)`. It is stored with the fit and used by `rho12`,
  `predict_parameters`, `update` and `bootstrap_*`.
- `iterations = k`: a cap on optimiser iterations for the same model.

## 3a. Decisions and Rejected Alternatives
- The default limit stays 0.99999999. A new default would change existing nearly collinear fits.
- `DRMControl(maxit = ...)` stays refused on bivariate models, because `test_lane_n3_drmcontrol.jl`
  requires that refusal. The separate keyword follows `q4_iterations`. The refusal now names it.
- The convergence rules are unchanged. With drmTMB's limit the optimiser finishes and the status
  is `:boundary`. The non-convergence at the default limit belongs to that limit.

## 4. Files Touched
`src/gaussian_bivariate.jl`, `src/control.jl`, `src/summary.jl`, `src/gaussian_core.jl`,
`src/inference.jl`, `src/comparison.jl`, `test/test_2019_biv_rho_limit.jl`,
`news/2019-biv-rho12-limit.md`, this file and its check-log row.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-29-biv-rho12-limit.md`.

## 6. Tests of the Tests
Before the change, the new file had 18 passes, 1 failure and 4 errors.

## 7a. Issue Ledger
#2019 stays open: the owner decides whether these keywords settle it.

## 8. Consistency Audit
Every use of `RHO_GUARD` outside the fitters was read. `predict_parameters(fit; type = :link)` without
data used the default limit for fits with an LKJ prior too; it now uses the limit of the fit.

## 9. What Did Not Go Smoothly
A first run of the neighbouring tests used the package environment, which lacks the test packages. It
was stopped and repeated with `test/Project.toml`.

## 10. Known Residuals
R was not run here. The R values are those of #2019; the limit was read in `src/drmTMB.cpp`.

## 11. Team Learning
A limit inside a likelihood must be stored with the fit, or predictions and refits use another model.

## 12. Cross-Product Coverage
Not covered: `method = :REML`, random or structured effects, bivariate Student-t and LogNormal (all
refuse the keywords by name), and the R bridge, which does not pass them. `eval.max` has no
counterpart. One L-BFGS iteration does not give the estimates of one `nlminb` iteration.
