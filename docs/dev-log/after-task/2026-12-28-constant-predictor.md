# A predictor that never varies is named

## Goal
A Binomial `sd(species, phylogenetic) ~ z` fit with constant `z` returned meaningless coefficients
and did not say why. Name the predictor, in this and in the neighbouring cases.

## What changed
- `_sd_group_design` (every `sd()` formula passes through it) refuses, at fit time only, a predictor
  that is aliased and takes one value on the rows used.
- The `fixed_effect_rank_deficiency` warning says when an aliased predictor never varies.
- The check now also runs for two-response fits, and on the observed rows for Gaussian fits.

## Choices
- `sd()` is an error because a rank-deficient `sd()` design was already an error on most routes.
  Other parameters keep the warning and the not-converged flag.
- `sd(g) ~ 0 + z` with a constant non-zero `z` is accepted: it is a rescaled intercept.
- drmTMB (read only, not run) includes `sd()` designs in its rank check and warns; this twin errors.

## Evidence
See `docs/dev-log/check-log.d/2026-12-28-constant-predictor.md`.

## Not done
- A `sd()` design that is rank-deficient for another reason (two collinear predictors) is unchanged.
  PR #2011 adds that for one Gaussian route.
- A typed `sd(...)` target still prints the rank warning with its internal block name
  (`__sd_target_1`) before the error.
- `test_biv_re_include.jl:366` fails on main on Julia 1.12.6; not touched.
