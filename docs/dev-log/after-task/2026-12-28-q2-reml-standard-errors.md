# REML standard errors for two responses with one structured effect

## 1. Goal
Give two-response REML fits the standard errors and the stored objective of the likelihood that was
maximised. Settles the two-response structured part of brain decision D-342. Refs #2065, #2025.

## 2. Implemented
- `fit.nll` is the restricted objective; `gradient`, `hessian`, `check_drm`, `convergence_status` and
  profile intervals follow from it.
- `vcov` is its inverse Hessian, from the exact score (`_q2_reml_hessian`, `src/aireml.jl`).
- `objective_at` works on these fits. When a variance is changed, the means move to their GLS values.

## 3a. Decisions and Rejected Alternatives
- Shinichi asked for this on 28 December 2026 ("You can work on all these 1, 2, 3 as one by one, get things
  finished"). D-342 option A, the restricted objective, is what was built.
- Second differences of the likelihood were kept for ML only: slower, and less accurate here.
- A two-point difference of the score was replaced by a five-point one after the review (section 9).
- A separate branch and PR, so that #2078 keeps its scope.

## 4. Files Touched
`src/aireml.jl`, `src/gaussian_bivariate.jl`, `src/objective_at.jl` (one line), `test/test_aireml.jl`,
`test/test_q2_structured_vcov.jl`, `test/fixtures/aireml_drmtmb/` (standard errors added; other values equal
to 3e-9), developer note section 10, `docs/src/capabilities.md`, `news/2065-q2-reml-standard-errors.md`.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-28-q2-reml-standard-errors.md`.

## 6. Tests of the Tests
Three planted faults (sign of `J`, missing `J'S J`, missing unit scaling) each failed gate GS. The tests for
the two review findings were run before the fixes and failed.

## 7a. Issue Ledger
- #2025 (two-response REML fits reported as not converged): fixed for the structured models here. Left open
  for its owner to check against its full scope.
- #1976 and draft PR #1999 change `objective_at` for other REML fits. PR #1999 differentiates the stored
  objective with dual numbers, which this route cannot take, so its new code must keep the
  `_Q2REMLObjective` line. The two changes touch neighbouring lines.

## 8. Consistency Audit
`test_q2_structured_vcov.jl` pinned the ML objective on purpose, so that a change like this could not pass
unseen. That test now pins the restricted one. A scan of eleven REML models found eight that still store the
ML objective: fixed effects with `sigma ~ z`; `(1 | g)` with constant and with modelled sigma; crossed
intercepts; `relmat`; two responses with fixed effects only; two responses with `(1 | p | g)`; and q = 4.
For them `gradient(fit)` is not near zero at the estimate. They are unchanged.

## 9. What Did Not Go Smoothly
- The first version passed every test, yet gave no standard errors at all at a residual SD of 1e-4, and
  `objective_at` kept the old means. An independent reviewer found both.
- Two tests used seeds whose data differ between Julia versions. They now use stored data.
- Faults were planted while other tests were still running from the same folder. Those tests were run again.

## 10. Known Residuals
- Residual SD 1e-4 beside a group SD near 1: standard errors within 1 percent of the dense value, not closer.
- One row per group: the group and residual covariances are weakly separated, and standard errors are large.
- `convergence_status` can say `:degenerate` when the responses differ in units by a factor of about 1e6,
  because its rule for `vcov` depends on units. Seen, not changed.

## 11. Team Learning
Data simulated from a seed are not the same data on another Julia version. Store any data set a test depends on.

## 12. Cross-Product Coverage
Covers: Gaussian, two responses, `method = :REML`, one shared `phylo`, `relmat`, `animal` or `spatial`
intercept, constant residual SDs and correlation; from R through `engine = "julia"` for `phylo`, `relmat`, `spatial`.
It does NOT cover: ML; q = 4; ordinary `(1 | p | g)`; fixed effects only; one response; coverage of the
intervals in simulation; `bootstrap_result`, which still stops with a `BoundsError` on these fits.

Memory receipt: D-342 set the choice of objective. Golden Set: not run.
