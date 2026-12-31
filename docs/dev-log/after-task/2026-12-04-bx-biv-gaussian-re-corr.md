# Bivariate Gaussian ordinary intercept pair on current main

## 1. Goal

Refresh #1320 for the labelled random-intercept pair on both means in scorecard row `bx_biv_gaussian_re_corr`.

## 2. Implemented

Replayed the non-merge changes of `d47eeb656` on `ffe6b6f33`. Julia fits the (1 | p | g) pair and stores its covariance in `:groupcov`, separate from residual `rho12`. The public fit accepts ML and REML for this route. Explicit `priors` get a route-specific error.

## 3a. Decisions and Rejected Alternatives

Retained main's spatial input guard, sigma-block simulator, test project, and frozen shard layout. Test discovery picks up the new files. Used the archived R fit with its original convergence flag, seed, and input rows. Carried over the existing pre-change reference comparisons and added a fit-state check that runs on every Julia version.

## 4. Files Touched

The port adds `src/gaussian_bivariate_re.jl` and connects it to the bivariate entry point, fitted values, simulation, summaries, and variance component comparisons. It carries the original test files, fixture generators, generated data and references, and news fragments. The new refusal test is in `test/test_bivariate_refusals_1094.jl`. This report and the dated check-log entry record the replay.

## 5. Checks Run

- Main at `ffe6b6f33` refused the harness call in `_split_bivariate_q4_rhs`. Detached #1320 at `d47eeb656` passed 424 checks in its four `test_bivariate_ordinary_re*.jl` files on Julia 1.13.4.
- On the archived seed-20261203 data, both the detached and refreshed Julia fit returned logLik −621.0552285793708, versus archived drmTMB logLik −621.055228582439. Both reported 300 observations and non-convergence. All seven shared coefficients and SEs and the log-likelihood met the scorecard bounds of relative tolerance 1e-4 and absolute tolerance 1e-6.
- The unmodified comparator returned `FAIL` on unequal coefficient keys. It treats the Julia covariance as an intercept/slope pair and omits the two R SD keys. The analytic fit with group covariance fixed at zero returned logLik −621.0552285793707.
- The updated refusal test passed 16 checks on Julia 1.13.4. The sparse q=4 benchmark returned logLik −256.5100 and `converged=true`.
- The four focused ordinary-pair files passed 424 checks on the refreshed source before the new interior assertions were added. The new balanced ML regression then passed all 21 checks at the same scorecard tolerance, including natural-scale covariance summaries and their SEs. The inherited rejection fixture hit the ML guard on 4 of 12 trial vectors on this Mac, below its required 9. Detached #1320 reproduced the same result on the same Julia and hardware.

## 6. Tests of the Tests

On the port before the prior error change, the new refusal test failed on the error text. After the change it passed. The archived data exercise formula admission and the zero-variance boundary. The carried interior fixtures check estimates at nonzero group variance.

## 7a. Issue Ledger

Refs [#1094](https://github.com/itchyshin/DRModels.jl/issues/1094) and [scorecard #1689](https://github.com/itchyshin/DRModels.jl/pull/1689). Source draft [#1320](https://github.com/itchyshin/DRModels.jl/pull/1320).

## 8. Consistency Audit

Checked the group covariance name and fitted/residual defaults against the implementation and updated the docstring and news fragment. Parity fixtures contain generated values and scripts calling drmTMB. The Julia likelihood remains independently implemented.

To run the original worked interior example from the repository root with the test dependencies available:

```julia
include("test/biv_ordinary_re_helpers.jl")
data = _bre_data("interior_bal.csv")
fit = drm(_BRE_F0, Gaussian(); data)
loglik(fit)
fit.ranef.Sigma_g
```

## 9. What Did Not Go Smoothly

The archived R fit estimated group SDs of 7.20e-6 and 3.90e-6. The Julia values were 9.72e-11 and 2.93e-11. The group correlation and its uncertainty are weakly identified in this cell.

## 10. Known Residuals

The scorecard still requires names for the paired covariance and a fixture with an interior group covariance for numerical qualification of that block.

## 11. Team Learning

Memory receipt: used the operating contract, lane preflight, and the DRM.jl load-first guidance on source-bound comparison and compute routing. Golden Set: outside this replay's scope.

## 12. Cross-Product Coverage

Covers ordinary Gaussian mean-intercept pairs, including the archived ML scorecard call and the existing interior ML and REML fixtures. This replay does NOT cover group effects on the scale formulas, prior weights, known sampling covariance, priors, or partly observed rows kept in the fit.
