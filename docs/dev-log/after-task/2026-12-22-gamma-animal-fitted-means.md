# Fitted means and named coefficients in DRModels.jl

## 1. Goal

Give users the same named coefficient blocks and the same fitted means for a
Gamma animal model in R and Julia.

## 2. Implemented

`fixef(fit, param)` returns one named block. `fitted()` and `residuals()` use the
fitted animal effects for this model. Both guides show the matching calls.

## 3a. Decisions and Rejected Alternatives

Two existing behaviours were documented and left unchanged, because changing
them needs a maintainer decision: default quantile residuals in Julia, and
`fitted()` through `engine = "julia"`, both use zero-effect means for this model.
Assumptions made without asking: none.

## 4. Files Touched

- `src/gamma.jl`, `src/gaussian_core.jl`
- `test/test_gamma_animal_intercept_slope_sd.jl`, `test/test_coverage_accessors.jl`
- `docs/src/rosetta.md`, `news/gamma-animal-q2-fitted-and-fixef-param.md`

## 5. Checks Run

- Julia 1.10.14 and 1.13.5 on Totoro: 44 checks in
  `test_gamma_animal_intercept_slope_sd.jl` and 40 in
  `test_coverage_accessors.jl`, no failures or skips.
- The R and Julia guide blocks were run as written on one 512-row dataset. See
  the pull request for the gaps at the final commit.

## 6. Tests of the Tests

The Julia fitted-mean test fails when intercept and slope effects are swapped,
when the slope variable is dropped, and when the effects are not refreshed.

## 7a. Issue Ledger

Deferred: `test-gamma-animal-q2-cross-engine-sd.R` stops with "Julia Gamma SD
predictions do not align with animal groups". It fails the same way without
this change.

## 8. Consistency Audit

The fitted-value lists in the guide and the `fitted()` help text now name this
model.

## 9. What Did Not Go Smoothly

The guide first claimed a zero-effect gap of 1.85e-9. A fresh run on Julia
1.10.14 gave 1.06e-8, so the text now says about 1e-7. The guide also used
`se = false`, which made a converged fit report `false`.

## 10. Known Residuals

Agreement is shown on one simulated dataset. The two behaviours in section 3a
remain.

## 11. Team Learning

Run a guide on every supported Julia version before quoting a gap.

## 12. Cross-Product Coverage

Covers Gamma `animal(1 + x | g)` with `sigma ~ 1` and one `sd()` formula each
for the intercept and slope. It does NOT cover other families, `animal(1 | g)`
without an `sd()` formula, the R bridge, or default quantile residuals.
