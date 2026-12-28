# exceedance() parity with drmTMB (refs #2050)

## 1. Goal

Make `exceedance()` answer as `drmTMB::exceedance()` does on random-effect Gaussian, LogNormal and
CumulativeLogit fits, and on the other families that share the same per-row CDF.

## 2. Implemented

`src/exceedance.jl`: fitted rows use `predict(fit)` (conditional on the modes), `newdata` rows use
`predict_parameters(fit, newdata)` (population level). Families: Gaussian, LogNormal,
CumulativeLogit, Student, Gamma, Beta, Poisson, NegBinomial2, Binomial, BetaBinomial. `threshold`
may be one value per row. Ordinal thresholds are floored (drmTMB #2101).

## 3a. Decisions and Rejected Alternatives

The CDF map is the existing `_conditional_dist`, not a second copy. `fitted_distribution()` is left
Gaussian-only: the issue is about `exceedance()`.

Assumptions made without asking: the Julia-only behaviour of returning `NaN` for a `NaN` threshold
is kept (drmTMB errors). If it should error, that is a one-line change.

## 4. Files Touched

`src/exceedance.jl`, `src/DRModels.jl` (comment), `test/test_exceedance.jl`,
`test/parity/fixtures/exceedance-2050/`, this report.

## 5. Checks Run

Kohaku, Julia 1.12.7, one thread. `test/test_exceedance.jl`: 226 of 226 pass.
`test/test_api_stability.jl`: 230 of 230 pass. The three calls in the issue now return values.
The full `Pkg.test()` was not run.

## 6. Tests of the Tests

The new family testset errored on all 11 cases before the change.

## 7a. Issue Ledger

Refs #2050. Not closed.

## 8. Consistency Audit

Two earlier assertions changed on purpose: Poisson and random-effect or phylogenetic fits are no
longer refused. A zero-inflated fit and `meta_V` fits are still refused.

## 9. What Did Not Go Smoothly

The first drmTMB comparison differed by up to 0.0017 on ordinal fits. drmTMB uses Laplace and the
DRModels default is adaptive quadrature. Refitted with Laplace, the two agree within 1e-7.

## 10. Known Residuals

Not implemented, although drmTMB covers them: zero-inflated and hurdle counts, zero-truncated NB2,
skew-normal, Tweedie, zero-one beta, bivariate Gaussian (`response`), `meta_V`. A plain
`sigma ~ (1 | g)` fit keeps no sigma modes, so its fitted rows are refused; `newdata` works.

## 11. Team Learning

Compare engines on the same integral approximation before reading a difference as a bug.

## 12. Cross-Product Coverage

Oracle-checked against drmTMB 01818d55: the ten families on fitted and `newdata` rows, both tails.
The random-effect cases are one random intercept each. Random slopes and crossed effects were not
checked. `phylo(1 | g)` was checked against `fitted()` only, not against drmTMB.
