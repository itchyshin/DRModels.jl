# Logical reference values: first observed value, on the fitted rows

## 1. Goal
`prediction_grid` and `centile_data` hold a logical predictor as drmTMB does (refs #2153, #2156).

## 2. Implemented
`_reference_scalar` has `Bool` and `Union{Missing,Bool}` methods, and `centile_data` uses them for logical columns.
`centile_data` drops rows with a missing response or predictor before it takes reference values and the covariate
grid, except for a `miss_control(response = "include")` fit, where it keeps every row. An empty `Bool` array still
gives `NaN`. A response column that is missing in every row drops nothing.

## 3a. Decisions and Rejected Alternatives
The rows are recomputed from `data`, because a `DrmFit` does not store them. The `include` policy cannot be read
from the row vectors, so the fit records it as the bookkeeping entry `scales[:response_included]`, which the
`_with*` rebuilders carry. A new `DrmFit` field was rejected: every rebuilder would have had to pass it on.

## 4. Files Touched
`src/gaussian_core.jl`, `src/adequacy_plots.jl`, `src/missing_data.jl`, `test/test_2153_reference_logical_fitted_rows.jl`, `news/`, this report.

## 5. Checks Run
Julia 1.12.7 on Kohaku, one thread, at most 4 cores. 51 targeted test files (including the two runner self-tests):
3393 passes, 1 broken (`test_offset_owls_parity_938`), 0 failures.
After merging `main` (one conflict in `_scales_bookkeeping_key`; both entries kept), 18 affected files: 2162 passes, 0 failures.
The full suite was not run.

## 6. Tests of the Tests
Before the first fix the first test set had 2 passes, 4 failures and 2 errors, with `flag = 0.6667` among them.
Before the review fixes the new `include`, empty-`Bool` and all-missing-response test sets failed (24 passes,
3 failures, 4 errors in the file; one of the errors was a wrong keyword in the test, since corrected).

## 7a. Issue Ledger
#2153 and #2156, both left open.

## 8. Consistency Audit
`prediction_grid` takes no fit, so it cannot know which rows were fitted; it holds what the caller passes.

## 9. What Did Not Go Smoothly
drmTMB is not installed on Kohaku, so the #2156 numbers are the recorded ones.

## 10. Known Residuals
For a character predictor drmTMB holds the first observed value; `centile_data` holds the first in sorted order
(from reading drmTMB source; unchanged here).

## 11. Team Learning
`Bool <: Number`: a method on numeric arrays also takes logical columns.

## 12. Cross-Product Coverage
Covers: Gaussian fixed effects, missing response and missing predictor; `include` with fixed effects, `(1 | g)`
and `offset()`. It does NOT cover: Student fits, structured-effect fits. `mi(x)` fits have no `centile_data` method.
