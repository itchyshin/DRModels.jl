# Gaussian REML fits with two nearby peaks

## 1. Goal

Find the higher restricted likelihood when a Gaussian model with one structured intercept has two turning points between adjacent search points. Refs #2065.

## 2. Implemented

In the first eight-row example the fit reported convergence at a group SD of 1.6742. The revised search finds 2.2068. Restricted log likelihood rises from −12.064023 to −12.059904. Both solutions occur in drmTMB when started at different values.

The search now samples the log SD ratio at half-unit intervals. Where a cubic through adjacent values and slopes suggests another turn, the solver checks the actual profile. It refines brackets on the extended grid too. The profile sums squared residuals directly and uses one QR factorization per evaluation. If all points fail, the existing L-BFGS fallback takes over.

## 3a. Decisions and Rejected Alternatives

I chose a bounded search to limit the work per fit. A half-step scan alone misses the first case. Its slopes at 1 and 1.5 have the same sign. The extra check finds the negative slope between them. No convergence tolerance changed.

## 4. Files Touched

- `src/aireml.jl`
- `test/test_w76_reml_profile.jl`
- `test/fixtures/w76_reml_profile/generate.R`
- `test/fixtures/w76_reml_profile/reference.csv`
- `docs/src/developer-notes/aireml-gaussian.md`
- `news/w76-reml-profile.md`
- `docs/dev-log/check-log.d/2026-12-29-w76-reml-profile.md`
- `docs/dev-log/after-task/2026-12-29-w76-reml-profile.md`

## 5. Checks Run

Julia 1.13.5 with `--check-bounds=yes -O1` passed 117 checks in `test/test_w76_reml_profile.jl`. The three examples used the higher likelihood from two R starts. The `relmat` and `animal` fits agreed with those values within 1e-8, the coefficients on the fitted scale within 2e-7 and the log residual SD standard errors within relative tolerance 1e-5.

`Rscript test/fixtures/w76_reml_profile/generate.R` reproduced the CSV byte for byte with drmTMB 0.9.0, TMB 1.9.27 and R 4.6.2. The installed build recorded no Git revision. Its shared library SHA-256 was `41a4c84a766c76ab8018c46fb9b2bcf7ebe704a992ec09088518e2ee85c13ce3` and its R database SHA-256 was `74cf5e0c7940bafb382b151625909f49a71441165a4b10d0f73ad97d0a2836a6`.

Eight neighboring files passed 529 checks with the same flags. The two `test_gaussian_reml_routes` files accounted for 371 of those. The other 158 covered structured fits, missing responses, scaled predictors, convergence and scale design. The R comparison tests emitted warnings about tree height and a singular Hessian at a boundary. No test tolerance changed.

## 6. Tests of the Tests

On base `8928f7e`, 34 of the first 109 checks failed. One fit converged at the lower peak. The other two needed L-BFGS. Direct evaluation also lost precision on small responses and overshot an optimum beyond the initial grid. The saturated-design test failed separately before the solver began rejecting a profile with no finite point.

## 7a. Issue Ledger

[Issue #2065](https://github.com/itchyshin/DRModels.jl/issues/2065) remains open for the wider Gaussian solver work. This change covers the one-response search. It leaves the choice between ML and REML to the caller.

## 8. Consistency Audit

An independent review checked the three likelihoods against the analytic contrast calculation and identified the need to test the zero group variance limit. That check and the forced L-BFGS fallback both pass. The worked example in section 8 of the developer note uses the first row of the CSV.

## 9. What Did Not Go Smoothly

The first temporary test runner created bare Julia modules. Two existing files needed both `include` and `eval`. The rerun used ordinary modules without changing either test.

## 10. Known Residuals

A finite scan can still miss narrow turns. The examples establish numerical agreement for these designs. They do not measure how often a second peak occurs. The full package suite and timing benchmarks were outside this check.

## 11. Team Learning

Memory receipt: the DRM.jl routing note and the parity scorecard distinguish a matched likelihood from agreement on estimates and standard errors. The checks cover all three. The cross-repository branch check separated this work from other local parity fixes.

Golden Set: not run. The regression uses a new analytic example with a known second peak.

## 12. Cross-Product Coverage

The search serves one-response Gaussian REML with a constant residual SD and one relatedness, animal or spatial intercept. The new R examples use relatedness matrices. Julia also checks the same matrices through the animal model. This change does NOT cover bivariate AI-REML, random effects on scale, non-Gaussian models or a change to the ML default.
