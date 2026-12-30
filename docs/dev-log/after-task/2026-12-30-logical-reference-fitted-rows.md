# Logical reference values: first observed value, on the fitted rows

## 1. Goal
`prediction_grid` and `centile_data` hold a logical predictor as drmTMB does (refs #2153, #2156).

## 2. Implemented
`_reference_scalar` has `Bool` and `Union{Missing,Bool}` methods, and `centile_data` uses them for logical columns.
`centile_data` drops rows with a missing response or predictor before it takes reference values and the covariate grid.

## 3a. Decisions and Rejected Alternatives
The rows are recomputed from `data`, because a `DrmFit` does not store them.

## 4. Files Touched
`src/gaussian_core.jl`, `src/adequacy_plots.jl`, `test/test_2153_reference_logical_fitted_rows.jl`, `news/`, this report.

## 5. Checks Run
Julia 1.12.7 on Kohaku, one thread. Eight targeted files, 927 passes, 0 failures; two runner self-tests, 60 passes.
The full suite was not run.

## 6. Tests of the Tests
Before the fix the first test set had 2 passes, 4 failures and 2 errors, with `flag = 0.6667` among them.

## 7a. Issue Ledger
#2153 and #2156, both left open.

## 8. Consistency Audit
`prediction_grid` takes no fit, so it cannot know which rows were fitted; it holds what the caller passes.

## 9. What Did Not Go Smoothly
drmTMB is not installed on Kohaku, so the #2156 numbers are the recorded ones.

## 10. Known Residuals
Both from reading drmTMB source, not run. Under `miss_control(response = "include")` drmTMB appears to keep the
rows with a missing response in `object$data`; `centile_data` leaves them out. For a character predictor drmTMB
holds the first observed value; `centile_data` holds the first in sorted order. Neither is changed here.

## 11. Team Learning
`Bool <: Number`: a method on numeric arrays also takes logical columns.

## 12. Cross-Product Coverage
Covers: Gaussian fixed effects, missing response and missing predictor.
It does NOT cover: Student fits, random-effect fits, `mi(x)` fits.
