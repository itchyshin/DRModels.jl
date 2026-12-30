# A one-column `sigma` predictor was ignored in Gaussian `phylo` fits

## 1. Goal
Fit or refuse `phylo(1 | g)` with `sigma ~ 0 + x`. It returned the `sigma ~ 1` fit with no message.

## 2. Implemented
The sparse phylogenetic fitters are used only when the `sigma` design is an intercept: one column, all ones.
The old test counted columns, and `sigma ~ 0 + x` also has one. ML now uses the dense fitter, as for
`sigma ~ x`. `method = :REML`, `algorithm = :em` and `algorithm = :sparse_lbfgs` stop with an error, as for
`sigma ~ x`.

## 3a. Decisions and Rejected Alternatives
- REML routes that fit `sigma ~ 0 + x` correctly (`relmat`, `animal`, `(1 | g)`, `(0 + x | g)`, crossed
  intercepts, `phylo(1 + x | g)`) are left alone, although a comment there says that no `sigma` predictor is
  accepted.
- A constant column that is not one goes to the dense fitter, because the sparse one would report its
  coefficient on the wrong scale.

## 4. Files Touched
`src/gaussian_core.jl` (four conditions), `src/location_only.jl` (helper, two internal guards), new
`test/test_sigma_one_column.jl`, `news/sigma-one-column-phylo.md`.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-29-sigma-one-column-phylo.md`.

## 6. Tests of the Tests
On the old code the new test failed for `phylo(1 | g)` with the default search, `:sparse`, `:sparse_lbfgs` and
`:em`, and with missing responses. The judge is a dense likelihood that shares no code with the fitters.

## 7a. Issue Ledger
No issue existed. Two reviewers had suspected the fault from the code on 28 December. The check that showed it
came from the GLLVM session: compare the fitted log-likelihood with that of the simpler formula.

## 8. Consistency Audit
Every test for one `sigma` column in `src/` was read. The Beta, Gamma, NegBinomial2, Tweedie and Student fitters
that need `sigma ~ 1` check the formula or the all-ones column before they start. The three refusals in
`gaussian_lss.jl` and `gaussian_ordinary_q34_sd.jl` still let `sigma ~ 0 + x` through under REML, and the
answers are right. A one-off scan of `sd(g) ~ w` with `relmat`, `phylo` and `(1 | g)` equals the dense likelihood
to six decimals under ML and REML. In `(1 + x + w | g)`, and with two responses (fixed effects, `(1 | p | g)`),
the log-likelihood differs from the `sigma ~ 1` fit, so the predictor is read. Two-response `phylo` and `relmat`
refuse it. drmTMB 0.9.0 fits the model that failed here correctly.

## 9. What Did Not Go Smoothly
The first version of the test had the two SDs of `phylo + (1 | h)` in the wrong order and reported a fault that
was not there.

## 10. Known Residuals
The dense fitter is slower than the sparse one on large trees.

## 11. Team Learning
A count of parameters does not reveal a predictor that is replaced by an intercept. Compare log-likelihoods too.

## 12. Cross-Product Coverage
Covers: Gaussian, one response, 15 mean structures, ML and REML, `sigma ~ 0 + z`.
It does NOT cover, in the committed test: `sd()` formulas and two responses (scanned once); non-Gaussian fits (read,
not run).
