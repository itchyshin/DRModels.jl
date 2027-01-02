# Covariance and status of split four-component fits

## 1. Goal
Make the covariance of a split q=4 fit use the coordinates the optimiser moved, and check what
reads it: standard errors, Wald intervals and the convergence status. Refs #2024.

## 2. Implemented
- `_q4_fd_vcov` takes `pinned` coordinates and differences the score over the others only.
- The fit records which entries were held (`ranef.lc_zero`); `_pinned_coords(fit)` reads them.
- `convergence_status` leaves held coordinates out of the Newton step, the positive-definiteness
  test and the standard-error test. Their score is not zero at the optimum.
- `check_drm`, `bridge_diagnostics`, `coeftable` and `show` judge the estimated block.
- `bias_correct` treats a held coordinate as a constant.

## 3a. Decisions and Rejected Alternatives
- Held coordinates have `NaN` rows and columns in `vcov`. This is what the package already does for a
  log SD held at its clamp (`_vcov_with_fixed_coords`). Zero was rejected: `stderror` maps a zero
  variance to `Inf`, and 0 reads as a perfectly estimated parameter.
- `vcov` keeps its 17 by 17 size, so indices into `coef(fit)` still work.
- `hessian(fit)` and `gradient(fit)` are unchanged: they are derivatives of the likelihood in all of
  `theta`.

## 4. Files Touched
`src/gaussian_bivariate.jl`, `src/convergence_status.jl`, `src/inference.jl`, `src/introspection.jl`,
`src/control.jl`, `src/bias_correct.jl`, `test/test_2024_split_q4_vcov.jl`,
`news/2024-split-q4-covariance.md`, this report and its check-log entry.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-29-split-q4-covariance-2024.md`.

## 6. Tests of the Tests
On the unchanged source the new test file gives 25 passes and 23 failures. On the fix all 48 pass.

## 7a. Issue Ledger
- #2024: addressed here.
- #2041 (counts of parameters include the held entries): open, not changed. `dof` is 17 where drmTMB
  has 13, so AIC and BIC of split fits are too large.
- #2040, draft PR #2053: adds the same `lc_zero` field and a drmTMB rule for the status. The field is
  the same; the PR touches neighbouring lines.

## 8. Consistency Audit
The two q=4 constructors (`phylo`; `relmat`, `animal`, `spatial`) shared the fault and are both fixed.
The log-normal route wraps the Gaussian fit and is tested. `fit_q4_sparse_tmb(...).status` already left
the held entries out. REML fits use the same builder; no REML source file was edited, and a split
REML fit still does not read `:converged`.

## 9. What Did Not Go Smoothly
The fixture file named in the issue, `test/test_structured_biv_ranef.jl`, is not in this repository.
The test simulates a 216-row data set of the same design, so the eigenvalues differ from the issue's.
`main` moved during the work and changed the same lines of the status code. It was merged in, and the
checks were run again on the merged code. Two lines (`check_drm`, `bridge_diagnostics`) merged without a
conflict but read the held entries again; both were corrected.

## 10. Known Residuals
- Profile intervals re-optimise all other coordinates, the held ones included. On the test's split fit
  `confint(fit; method = :profile, parm = :rho12)` stops with an error, before and after this change.
- The status of a split fit is read from the raw covariance: the centred-predictor rule of #936 skips
  any fit with a `NaN` variance. An uncentred `year^2` in a split fit can therefore still be flagged.
- The covariance of a REML split fit is still the ML curvature at the REML estimate.

## 11. Team Learning
A finite covariance does not show that this fault is absent. For the test's split model, none of the
data sets with seeds 1 to 14 gave a clearly negative eigenvalue in the 17-coordinate Hessian. Those fits
would have reported wrong standard errors with no "not positive definite" warning.
