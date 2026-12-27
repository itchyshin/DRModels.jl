# Partly observed pairs in bivariate lognormal and Student-t models: the Julia side

## 1. Goal

Make a bivariate lognormal fit with no complete response pair stop with a
message about the lognormal model, as the Student-t fit does, so that a user of
`biv_lognormal()` in R or `LogNormal()` in Julia sees the same plain statement.

## 2. Implemented

A review of the matching drmTMB work asked what native Julia does for a
lognormal fit with no complete pair. It does not fit silently. With
`miss_control(response = "include")` the Gaussian route that the lognormal fit
delegates to stopped with a message about "bivariate Gaussian responses". With
the default policy every row was dropped and the fit stopped with "every row has
a missing response". The lognormal fit now checks for a complete pair itself,
before delegating, and says "at least one row must observe both bivariate
lognormal responses to estimate rho12". The Student-t route already had its own
check.

## 3a. Decisions and Rejected Alternatives

The check sits in `src/bivariate_lognormal.jl` and not in the shared Gaussian
route, because the Gaussian message is correct for Gaussian fits. The default
policy still drops incomplete rows and still stops with its own message when
nothing is left. No default, tolerance or public name changed. Assumptions made
without asking: none.

## 4. Files Touched

- `src/bivariate_lognormal.jl`
- `test/test_bivariate_lognormal.jl`
- `news/bivariate-lognormal-no-complete-pair.md`
- `docs/dev-log/check-log.d/2026-12-22-bivariate-partial-pairs-bridge.md`
- `docs/dev-log/after-task/2026-12-22-bivariate-partial-pairs-bridge.md`

## 5. Checks Run

All runs were on Totoro at DRModels.jl `3284a29d4` with bounds checking, on Julia
1.13.5 and 1.10.14.

- `test_bivariate_lognormal.jl` 119, `test_bivariate_lognormal_weights.jl` 27,
  `test_bivariate_missing_default.jl` 97, `test_bivariate_student.jl` 17,
  `test_missing_response_bivariate.jl` 16, `test_bivariate_refusals_1094.jl` 13,
  `test_biv_lognormal_simulate.jl` 17, `test_coverage_accessors.jl` 40 and
  `test_gamma_animal_intercept_slope_sd.jl` 44 assertions passed on both versions.
- The drmTMB live bridge tests (64 partial-pair, 82 lognormal and 58 Student-t
  assertions) passed against this checkout on both versions with no skips.
- A fresh comparison of native R, native Julia and the bridge on one simulated
  data set per family, with five partly observed rows in each, passed 70 of 70
  checks on both versions, and caught six deliberately wrong comparisons. The
  largest log-likelihood gap was 1.5e-12 and the largest parameter gap 5.3e-07.
  The complete-pair filter written in the guide matched in all three. Scripts and
  output are in the evidence folder under
  `docs/dev-log/rank-selection/receipts/parity-finish/P5/`.

## 6. Tests of the Tests

Before the change the new test failed twice on the same data: the message named
the Gaussian model, which the test forbids. After the change it passes, and a
second data set with one complete pair is required to fit, so the check cannot
be a blanket refusal.

## 7a. Issue Ledger

Related to the audit of partial pairs behind DRModels.jl pull request 1743. No
issue is closed.

## 8. Consistency Audit

The bivariate Gaussian, lognormal and Student-t routes all stop with a message
that names their own family when no row has both responses. The Rosetta guide's
partial-pair paragraph and the drmTMB article describe the same limits.

## 9. What Did Not Go Smoothly

The first run of the comparison script reported six failures. All came from the
script, which lined up the bridge's parameter blocks by position although the
bridge returns them in alphabetical order. The script now matches by block name
and position. Both outputs are kept.

## 10. Known Residuals

Weighted lognormal fits still require complete pairs. Agreement was measured on
one simulated data set per family.

## 11. Team Learning

When a family delegates to another route, check which message the user sees. The
delegate's words can name the wrong model.

## 12. Cross-Product Coverage

Covers the residual fixed-effect bivariate lognormal fit with and without
partial pairs. It does NOT cover the structured phylogenetic, relatedness and
spatial routes, weights with partial pairs, REML, or interval inference.

## 13. Follow-up after main moved (22 December)

This branch now contains the Gamma animal branch and main at `9d4faed9a`; the
merge had no conflicts. Native Julia already refused Pearson and quantile
residuals for the bivariate lognormal and Student-t fits with an `ArgumentError`,
but no test covered it. Tests now check that `residuals(fit)` returns a
dictionary with the keys `:mu1` and `:mu2`, and that both types throw the
existing messages. The source is unchanged. The Rosetta guide now says how the
three routes (native Julia, native R, the R bridge to Julia) shape the residuals.
The correlation fix branch (`claude/near-one-corr-1366`) is not merged here; the
related tests were also run on a trial merge of it. Results are in the evidence
folder under `rank-selection/receipts/parity-finish/P5/main2075`.
