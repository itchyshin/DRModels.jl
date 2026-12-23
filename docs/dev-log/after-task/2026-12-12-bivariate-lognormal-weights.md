## 1. Goal

Apply prior weights to the lognormal change of variables for fixed-effect bivariate fits (audit D11-F4).

## 2. Implemented

The lognormal wrapper passes aligned prior weights to the Jacobian after dropping missing predictors and incomplete responses. The logged Gaussian fit reads the same weights through the shared control scope. A zero-weight row makes no Jacobian contribution.

## 3a. Decisions and Rejected Alternatives

The lognormal family reuses the Gaussian fixed-effect weight gate. This keeps the change in the family file and delegates the weighted optimization to the existing Gaussian routine. Requests to retain incomplete response pairs with weights produce an error, keeping the admitted Julia fit within the complete-pair native likelihood.

## 4. Files Touched

- `src/bivariate_lognormal.jl`
- `test/test_bivariate_lognormal_weights.jl`
- `test/fixtures/bivariate_lognormal_weights/make_r.R`
- `test/fixtures/bivariate_lognormal_weights/r_reference.tsv`
- `test/fixtures/bivariate_lognormal_weights/expected.meta.toml`
- `news/bivariate-lognormal-prior-weights.md`
- `docs/dev-log/check-log.d/2026-12-12-bivariate-lognormal-weights.md`
- `docs/dev-log/after-task/2026-12-12-bivariate-lognormal-weights.md`

## 5. Checks Run

All Julia runs used 1.12.6 and bounds checking.

- `julia +1.12 --project --check-bounds=yes --startup-file=no test/test_bivariate_lognormal_weights.jl` passed 15/15, including the native R likelihood and AIC comparisons.
- The combined runner loaded the full existing `test_bivariate_lognormal.jl` (114), `test_bivariate_missing_default.jl` (97), `test_biv_lognormal_simulate.jl` (17), `test_phylo_slope_refusal.jl` (29) and `test_twin_gap_471_bivln.jl` (30). All 287 assertions passed.
- `bench/run_sparse_tmb_nd.jl` in the same process converged with log likelihood −256.5084.
- `Rscript test/fixtures/bivariate_lognormal_weights/make_r.R` passed 11 checks with drmTMB 0.9.0 built from `8d950ba76517d6edf189fdf96404626fcf546e21`. The native weighted objective gave log likelihood −425.638966103809 and AIC 865.277932207619. Its unit-weight reconstruction agreed with public R, and the weighted result agreed with public weighted Gaussian on log responses plus the weighted change of scale.

## 6. Tests of the Tests

On DRModels.jl `ffe6b6f33d7076e07797a1c5d5d850d9572fd11d`, the regression command ended with one error at the weight gate and zero assertions reached. Enabling only that gate inside a separate Julia process gave 7 passes and 6 failures. The original likelihood shift was −7.126147 versus the weighted shift of 7.456775. The callback, AIC and Jacobian checks after omitted rows also detected the discrepancy.

## 7a. Issue Ledger

This draft addresses audit D11-F4. The existing behavior of unweighted incomplete pairs was reproduced and recorded in the lane decision notes for a separate model choice.

## 8. Consistency Audit

The Rose review traced the Gaussian control scope, omitted rows and the shifted likelihood fields. The Jacobian is constant with respect to the parameters. On the regression fixture the optimizer's coefficients and covariance match the Gaussian fit on logged data. The R reference contains generated numeric results.

## 9. What Did Not Go Smoothly

The shared weight gate refused fixed-effect lognormal fits before they reached the likelihood. The gate-only run isolated the arithmetic error before the production patch. Public drmTMB 0.9.0 also refuses explicit weights for this family. The fixture therefore calls its native TMB objective and uses a Newton step for the fixture optimizer when needed to meet the score bound.

## 10. Known Residuals

The unweighted inclusion option currently uses the coefficients from complete pairs and adds a Jacobian term from the observed cell of a partial row. On the diagnostic fixture, including that row changed the log likelihood from −366.139525 to −367.486713 with the same 159 complete pairs and coefficients. The probe checked this relationship in three assertions on Julia 1.12.6.

## 11. Team Learning

Check the public weight gate and the change-of-variables calculation independently. The log-scale fit can have the correct optimum while the original-scale likelihood and AIC are wrong.

<!-- Memory receipt: initial canonical routing, Graft and lane ownership checks. Golden Set: no known-mistake class was exercised. -->

## 12. Cross-Product Coverage

The tests cover the fixed-effect ML likelihood, its callable at a trial parameter vector, AIC and prior-weight alignment through the default row filters. Structured weight support and the unweighted incomplete-pair likelihood remain separate work.

<!-- Cross-product evidence marker: does NOT cover the structured weight and unweighted incomplete-pair estimands. -->
