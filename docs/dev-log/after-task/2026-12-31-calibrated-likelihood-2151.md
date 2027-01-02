# Bootstrap-calibrated likelihood for Gaussian covariance components

## 1. Goal

Offer a grid of candidate variance components, repeatabilities or
structured correlations while preserving the existing interval defaults.

## 2. Implemented

`calibrated_confset` supports ML and REML for one known kernel plus
constant independent variance. `calibrated_correlation_set` uses REML
for two complete traits with a common design. Both exports are experimental.

## 3a. Decisions and Rejected Alternatives

Each bootstrap sample comes from the model constrained at the candidate.
Re-estimating the other parameters under this constraint lets the reference
distribution change across the grid. A single universal cutoff would
discard that information.

## 4. Files Touched

The module includes `src/calibrated_confset.jl` and
`src/calibrated_correlation.jl`. The tests cover the new functions,
experimental API classification and the coupled REML reference step.
The package reference includes a worked example.

## 5. Checks Run

Julia 1.13.5 ran `Pkg.test()` with `DRM_TEST_SHARD=k/4` for each of the
four groups. The four selections covered 1,131 distinct test files under
the standard package settings. The groups reported 20,740, 16,094, 21,683 and 13,011 passes,
with 9, 2, 5 and 7 marked broken or skipped. The revised calibration file
also passed on its own with 68 univariate and nine correlation checks.
The sparse regression in `bench/run_sparse_tmb_nd.jl` converged at a
log likelihood of −256.5091.

## 6. Tests of the Tests

The Gaussian likelihood agrees with direct dense solves. The four-pair
example recovers the correlation 8/√221. Removing the structured variance
for one trait makes the correlation undefined. With shared simulated
responses the R and Julia decisions agreed on 16 univariate and five
correlation candidates.

## 7a. Issue Ledger

#2151 stays open for independent coverage and full-set validation.

## 8. Consistency Audit

Both functions are listed as experimental. Their inputs are matrices,
and neither replaces formula-based inference. The comparisons use
generated responses and independent calculations.

## 9. What Did Not Go Smoothly

In the coupled REML reference test for #2008, a decrease in the objective
could be smaller than floating-point summation error. Comparing the two
objective values at higher precision fixed the test without changing the
production optimizer or the 10⁻⁸ test threshold.

## 10. Known Residuals

A finite variance grid leaves its upper tail untested. A singular
candidate is unavailable. It cannot be rejected on that basis.

## 11. Team Learning

Check the gradient before accepting a very small objective change as
evidence of convergence. Use identical response panels across languages
when comparing bootstrap decisions.

## 12. Cross-Product Coverage

The univariate and two-trait checks cover the specified Gaussian models.
This evidence does NOT cover additional kernels, non-Gaussian responses,
model selection or the repeated-sample coverage of the returned sets.
