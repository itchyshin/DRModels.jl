# Truncated NB2 slope SD parity

## 1. Goal

Compare native drmTMB and DRModels.jl for a predictor-dependent random slope SD in a zero-truncated negative binomial model.

## 2. Implemented

The test fits `y ~ x + (0 + x | g)`, `sigma ~ 1`, and an SD of the `x` slope that varies with `z`. It compares one-node Laplace likelihoods, working-scale coefficients, and response-scale SD predictions for three new rows. The fixture generator calls the installed drmTMB package and writes synthetic data and numeric results.

## 3a. Decisions and Rejected Alternatives

Use Julia's `nAGQ = 1` to match native TMB's Laplace approximation. The default quadrature uses a different approximation. Use established count-parity thresholds of absolute `1e-3` for log likelihood and absolute plus relative `1e-5` for coefficients.

## 4. Files Touched

- `test/test_parity_trunc_nb2_slope_sd.jl`
- `test/fixtures/parity_trunc_nb2_slope_sd/{generate.R,data.csv,newdata.csv,reference.toml}`
- `docs/dev-log/check-log.d/2026-12-12-trunc-nb2-slope-parity-med.md`
- This report.

## 5. Checks Run

- R 4.6.0, native drmTMB 0.9.0 built from `8d950ba76517d6edf189fdf96404626fcf546e21`. The loaded library came from the lane's private installation. Its DLL SHA-256 was `90ecc6d87e54eb235f6c274975a9ab9062ecadf3944cb589a1e6b200d41185f1`. The reference gradient maximum was `1.13e-9`.
- `julia +1.13 --startup-file=no --color=no --project=. --check-bounds=yes -t 1 test/test_parity_trunc_nb2_slope_sd.jl` passed 8/8 on Julia 1.13.4.
- `test/test_truncated_negbinomial_sd_regression.jl` passed 27/27 with the same Julia version, bounds checks, and thread count.

## 6. Tests of the Tests

The comparison runs on unchanged Julia engine source. The row-order challenge swaps two predictor rows in a scratch copy while retaining the reference SD order. It failed the SD check (7 passed, 1 failed). Regenerating all three fixture files reproduced their SHA-256 hashes.

## 7a. Issue Ledger

This lane's third queue item calls for new parity coverage. The new test covers the unweighted truncated NB2 independent-slope SD cell.

## 8. Consistency Audit

The existing tests check recovery and compare Julia quadrature with a direct integral. This test adds a native drmTMB comparison at the same approximation, including the objective at R's coefficient vector and the fitted objective. A self-review checked test discovery, coefficient block order, source identity, and the license boundary.

## 9. What Did Not Go Smoothly

Setting only the dependency library in `R_LIBS` caused R to load an older drmTMB build. Putting the private library first and checking the loaded DLL resolved the build identity.

## 10. Known Residuals

The fixture exercises one unweighted model and one synthetic dataset. Full-package tests and R-Julia bridge behavior were outside this check.

## 11. Team Learning

Print the loaded DLL path before generating an R reference. R uses `R_LIBS` ahead of `R_LIBS_USER` when both name existing libraries. The DRM.jl routing manifest and lane preflight were checked. This test adds a numeric comparison without changing engine source.

## 12. Cross-Product Coverage

The comparison covers the model objective, fixed coefficients by block, and new-data slope SD predictions. It does NOT cover weighted fits, default multi-node quadrature, uncertainty, or other random-effect structures.
