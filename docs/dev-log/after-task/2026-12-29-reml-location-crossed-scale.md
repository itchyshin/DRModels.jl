# REML for a Gaussian mean intercept with crossed or phylogenetic scale intercepts

## 1. Goal
Fit the three Gaussian REML formulas of issue 2054, which drmTMB 0.9.0 fits and `drm` refused. Refs #2054.

## 2. Implemented
- `method = :REML` for `y ~ x + (1 | h)` with `sigma ~ 1 + phylo(1 | g)`, `sigma ~ 1 + (1 | j) + phylo(1 | g)`
  or `sigma ~ 1 + (1 | g) + (1 | j)`. Fixed-effect predictors on `sigma` are allowed.
- One Laplace approximation integrates the random effects and the `mu` and `sigma` coefficients. The
  phylogenetic block uses the tip correlation.
- `icc`, `repeatability` and `heritability` stop with drmTMB's reason on these fits.
- `simulate` and `bootstrap_result` draw every random effect afresh.

## 3a. Decisions and Rejected Alternatives
- ML still refuses these shapes. REML did not need it, and #2051 tracks it.
- Scope is the issue's three shapes with every term on its own grouping factor. One scale intercept
  under REML, repeated groupings and slopes keep their refusals.
- `fit.nll` follows the phylogenetic `sigma` REML fits: the restricted objective drives the status checks, and
  calling it gives the ML likelihood, so profile intervals warn that they are ML ones.
- The labelled pair `(1 | p | g)` is not touched. Its ratios are refused by drmTMB too (#2044) but not here.

## 4. Files Touched
`src/sigma_ranef_blocks_laplace.jl` (engine, router, simulator), `src/gaussian_core.jl` (dispatch, message),
`src/heritability.jl` (refusal), `src/inference.jl` (passes `tree`), `docs/src/capabilities.md`,
`news/2054-reml-location-crossed-scale.md`, `test/test_2054_reml_location_crossed_scale.jl`,
`test/fixtures/reml_location_crossed_scale_2054.R`, this report and its check-log row.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-29-reml-location-crossed-scale.md`.

## 6. Tests of the Tests
All three formulas were refused under REML before the change. The oracle in the test uses no package code, and
its restricted value away from the optimum matches drmTMB. The status test covers a fault in the first version,
which reported good fits as `:not_converged` because no objective was stored.

## 7a. Issue Ledger
- #2054: open. The three log-likelihoods printed in the issue were not reproduced, because its 224-row data are
  not in the issue or in the repository. drmTMB was refitted at the same commit on another 224-row dataset.
- #2051 (ML) and #2044 (ratios for the labelled pair): unchanged.

## 8. Consistency Audit
The ML kernel gained an optional prior precision; without it, its arithmetic is as before.

## 9. What Did Not Go Smoothly
The pinned dataset could not be found.

## 10. Known Residuals
- No simulation of bias or interval coverage. No restricted profile intervals.
- Dense algebra, at most 600 random effects and coefficients together.
- Missing responses are refused beside `phylo`; drmTMB drops those rows.

## 11. Team Learning
An issue that pins a likelihood should carry its data or the code that makes them.

## 12. Cross-Product Coverage
Covers: Gaussian, one response, `method = :REML`, the three shapes above.
It does NOT cover: ML; slopes; one scale intercept under REML; shared grouping factors; `relmat`, `animal` or
`spatial` on `sigma`; weights; the R bridge; other families.

Memory receipt: none used. Golden Set: not run.
