# AI-REML for every Gaussian REML model with random effects on the mean

## 1. Goal
Make AI-REML available for all Gaussian models where it is valid, not only `relmat`, `phylo` and two-response
structured intercepts. Refs #2065.

## 2. Implemented
- `src/aireml_general.jl`: one AI-REML loop for any set of random-effect blocks on the mean, any `sigma`
  predictors, `sd()` formulas and known sampling variances. Developer note section 13 derives it.
- The Gaussian REML routes call it first. The L-BFGS search takes over when it does not converge, and
  `algorithm = :lbfgs` selects that search directly.
- `method = :REML` now fits several models it used to refuse. `news/2065-aireml-all-gaussian.md` lists them.

## 3a. Decisions and Rejected Alternatives
- Shinichi asked for all Gaussian models before any test of other families (30 December 2026).
- `(1 | g)` uses AI-REML too, although its old search is 1.5 to 2 times as fast (4 ms against 6 ms with 128
  groups, 0.12 s against 0.25 s with 30,000 rows). The request was for all models. Shinichi can reverse this one route.
- One general loop, not one loop per model.
- Random effects on `sigma` and the four-axis model stay outside: their REML objective is a Laplace
  approximation, so the average information matrix does not apply.

## 4. Files Touched
`src/aireml_general.jl` (new), the Gaussian routes in `src/gaussian_*.jl`, `src/location_only.jl`,
`src/aireml.jl`, `src/control.jl`, `test/test_aireml_general.jl` (new), 15 existing test files, developer note
section 13, `docs/src/capabilities.md`, `docs/design/capability-status.md`, `news/`.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-30-aireml-all-gaussian.md`.

## 6. Tests of the Tests
Expected values come from dense likelihoods that share no code with the loop, and from the L-BFGS search. The
new checks for shifted covariates, for a mean without coefficients and for a tiny residual SD were written from
cases that gave wrong or failed results before the fixes in section 9.

## 7a. Issue Ledger
- #2065: this covers the Gaussian models left open there.
- drmTMB #1142: the R bridge has its own list of REML models. A separate drmTMB pull request widens it.

## 8. Consistency Audit
Tests, docstrings, error messages and the capability tables that said "REML is refused" were searched for and
updated together.

## 9. What Did Not Go Smoothly
Independent checks before the first push (3,360 simulated data sets and a review of the algebra) found:
- Standard errors of correlated blocks were wrong when the slope covariate was far from zero: 67% off at a mean
  of 60. The curvature is now taken in scaled coordinates.
- `y ~ 0 + (1 | g)` stopped with an error.
- A two-response fit with a tiny residual SD could report a meaningless likelihood. It now uses the old search.
- The SE of `sigma` was missing in 3 of 240 fits with the phylogenetic SD at zero.

A second independent check (1,889 fits against a 220-bit dense calculation) found three more, all now fixed:
- `phylo(1 | g)` with one row per tip stopped with an error in 26 of 600 small data sets, where the residual SD
  goes to zero. It now uses the old search there.
- `(1 + x | g) + (1 | h)` with a covariate about 5,000 SDs from zero reported standard errors up to 40% too small. The
  check for flat parameters took a well estimated correlation near -1 for a flat one.
- `relmat(1 | g)` lost the standard error of the intercept when the covariate was large or far from zero. This
  one was already on `main` (#2078).
- `y ~ 0 + phylo(1 | g)` also failed under REML, with either search. It now fits.

The full suite then found two error messages that no longer named every supported model. Both are complete again.

Two existing tests of the gradient at the optimum also failed: the loop stopped where the likelihood runs out of
digits, although the exact score still had some. It now takes that last step.

## 10. Known Residuals
- Still L-BFGS only, or refused: random effects on `sigma`; four axes; two responses with different predictors,
  missing values or weights; `sd()` formulas on trees with more than 500 species; an ordinary correlated block
  with `sd()`; `spatial` beside an ordinary term.
- Several terms with more than 200 random-effect columns have no fallback. If AI-REML does not converge there,
  the fit stops with an error.
- ML, not changed here: for `(1 + x | g) + (1 | h)` with a covariate 1,000 SDs from zero, the ML search stopped
  0.77 below the maximum and reported convergence. AI-REML reached the maximum. Centre such covariates under ML.
- When a variance is at zero the fallback is common (65 of 240 fits of `(1 + x | g)` in the edge cases).

## 11. Team Learning
Finite differences need coordinates scaled to the problem. Agreement of the likelihoods did not reveal the SE
fault; comparing the standard errors did.

## 12. Cross-Product Coverage
Covers: Gaussian, REML, one response and two responses with the same predictors. Does NOT cover: other families,
ML fits (unchanged), coverage of intervals for the newly opened models, or any claim that REML is better than ML
for them.

Memory receipt: D-414 records the REML objective used here. Golden Set: not run.
