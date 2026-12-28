# Wave 63 exceedance probabilities

## 1. Goal

Add the fitted-row and fresh-data exceedance calculations described in [#2050](https://github.com/itchyshin/DRModels.jl/issues/2050) within the Wave 63 file exclusions.

## 2. Implemented

`exceedance(DrmTMBExceedanceRule(), fit, threshold; newdata, lower_tail)` supports univariate Gaussian, LogNormal and CumulativeLogit fits. Fitted rows use the estimated group modes. Fresh rows set the group effects to zero. The tests exercise both calls with a random intercept in each family, and use varying residual scale in both continuous fits.

For LogNormal, the normal tail uses the log of a positive threshold and the fitted log-location. For CumulativeLogit, the lower tail at a cutoff in `[k, k+1)` uses the logistic CDF at cutpoint `k` minus the fitted location. The corresponding survival function computes the upper tail.

## 3a. Decisions and Rejected Alternatives

Use a selector defined in a tool because the exclusion list reserves the package source. The selector adds a distinct method signature so it can be loaded alongside the package API. Current open PR #2030 edits that API for bivariate Gaussian marginals. This slice uses the package's existing predictions and tail functions on univariate fits.

## 4. Files Touched

- `tools/DrmTMBExceedance.jl` and `test/test_w63_exceedance.jl`.
- `test/fixtures/w63_exceedance/` contains the seeded R generator, build provenance, input data, fitted-row probabilities and fresh predictions.
- This report and `docs/dev-log/check-log.d/2026-12-28-w63-exceedance.md`.
- The ignored `graft/` cache was moved outside the checkout. The five-line summary is in `/tmp/codex-w63/logs/prbody-DRModels.jl.md`.

## 5. Checks Run

Julia 1.13.5 passed 1,291 focused checks and 252 existing exceedance, distribution, ordinal, LogNormal and discovery checks with bounds checking. The 1,188 probability comparisons against native drmTMB passed at absolute tolerance 5e-6. Both ordinal tails recovered probabilities near 1.8e-35 with relative tolerance 1e-12 on a separate extreme grid.

R 4.5.3 used drmTMB 0.9.0 at source commit `01818d55ffdd94a0aa81c098c0b88c37a10ec8e4`. A fresh run of the generator reproduced the three CSVs byte for byte. The fixture directory records the installed code hash.

## 6. Tests of the Tests

The original Julia call refused the random-intercept Gaussian example. Before the new helper was written, the targeted test stopped at the missing tool. Changing the cutoff rule from floor to rounding in a scratch copy made 394 assertions fail, including 386 paired ordinal probabilities.

## 7a. Issue Ledger

[#2050](https://github.com/itchyshin/DRModels.jl/issues/2050) has a verified opt-in implementation. Package integration still needs the reserved exceedance files. #2049 needs the reserved SkewNormal fitter. The earlier local work on #2021, #2038 and #2039 was already recorded in the vault.

## 8. Consistency Audit

The same row order is used by each tail and by the reference. Two fresh rows share a predictor value and have different cutoffs. Gaussian fixed-effect output also agrees with the original Julia accessor. The comparator uses only R's public API, and its committed outputs are generated data.

## 9. What Did Not Go Smoothly

The default R library lacked drmTMB. The replay used an isolated install from the issue's source commit.

## 10. Known Residuals

The new method requires explicitly loading the tool. Fitted-row probabilities require the fit to retain the relevant conditional predictions. The full package suite was outside the local test batch.

## 11. Team Learning

Memory receipt: the `DRM.jl` route manifest, the parity scorecard, and the lane guard led to an isolated method and a pinned native R comparison. The case in WHAT-WORKS about predicting the training rows again as fresh data led to a direct check that the conditional probabilities differ from the fixed-effect probabilities on those rows.

Golden Set: retrieval benchmark work was outside this slice.

## 12. Cross-Product Coverage

The test covers two tails, scalar and row-specific thresholds, fresh and fitted rows, fractional ordinal thresholds, and the three named random-intercept models. It does NOT cover other families, bivariate marginals, known sampling variance, or forecasts that propagate parameter uncertainty.
