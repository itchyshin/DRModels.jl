# The nearly collinear fit is checked against an equivalent model

## 1. Goal
Stop the last check in part (f) of `test_biv_re_include.jl` from failing on some machines.

## 2. Implemented
`x1 + zc` with `zc = x1 + s * x2` is the model `x1 + x2`. The test compares the restricted log-likelihood (shifted by
log(s)), the slope and the group covariance with that model, at s = 1e-4 and 1e-6.

## 3a. Decisions and Rejected Alternatives
Removing the 1e-6 case was rejected: it is the case that shows the rank check does not refuse such a model.

## 4. Files Touched
`test/test_biv_re_include.jl`.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-29-collinear-test.md`.

## 6. Tests of the Tests
At s = 1e-6 the measured error in the log-likelihood is 0.0009 against a tolerance of 0.01. At 1e-4 it is 3e-8 against 1e-5.

## 7a. Issue Ledger
No issue existed.

## 8. Consistency Audit
ML at s = 1e-6 also gives the right fit with `converged = false`. Other test files were not searched for the same pattern.

## 9. What Did Not Go Smoothly
Nothing to report.

## 10. Known Residuals
A user with predictors this close can still see `not_converged` on a fit whose estimates are right.

## 11. Team Learning
Compare a hard fit with an equivalent easy one, not with a flag that rounding can change.

## 12. Cross-Product Coverage
Covers: bivariate `(1 | p | g)` with one response missing, REML.
It does NOT cover: ML or other models with nearly collinear predictors.
