# A repeated random-effect term is refused

## 1. Goal
Stop with an error when one random-effect term appears twice on one grouping, as drmTMB does. Shinichi chose
this on 29 December, after making the same choice for gllvmTMB.

## 2. Implemented
- `_split_ranef`, which every family uses, compares the coefficients of the ordinary terms on each grouping.
  `(0 + x | g) + (x + 0 | g)` and `(1 | p | g) + (1 | g)` now stop with an error.
- The R bridge compares the terms in the formula text, so `(1 | g) + (1 | g)` and `relmat(1 | g) + relmat(1 | g)`
  stop as well.

## 3a. Decisions and Rejected Alternatives
- StatsModels' `@formula` keeps one copy of an exact repeat before `drm` is called. A formula typed in Julia as
  `(1 | g) + (1 | g)` is therefore still fitted once, and the fit is right. Catching it needs a `@formula` of our
  own, which would clash with the one that StatsModels and GLM export. Not done.
- A repeated fixed term (`x + x`) is still merged, as in R.

## 4. Files Touched
`src/gaussian_ranef.jl`, `src/bridge.jl`, new `test/test_repeated_random_terms.jl`,
`test/test_bridge_prior_v2_dispatch.jl`, `news/repeated-random-terms.md`.

## 5. Checks Run
See `docs/dev-log/check-log.d/2026-12-29-repeated-random-terms.md`.

## 6. Tests of the Tests
On the old code 11 of the first 16 checks failed. The seven families all fitted the respelled repeat, and Poisson
reported convergence. The nine bridge checks were written after a run in which the bridge fitted exact repeats.

## 7a. Issue Ledger
No issue existed. A search over pairs of random terms, first run by the GLLVM session, raised the question.

## 8. Consistency Audit
`test_bridge_prior_v2_dispatch.jl` required a repeated intercept without a v2 prior to be fitted. That was the old
rule, so the test now expects the error, and its other checks use a formula without the repeat. Six non-Gaussian
families were run with 16 random-effect formulas each: no term was ignored, and overlapping terms such as
`(1 | g) + (1 + x | g)` were already refused. drmTMB 0.9.0 refuses the exact repeats of `(1 | g)`, `(0 + x | g)`,
`(1 + x | g)` and `relmat(1 | g)`. With two Gaussian responses, `(1 | p | g)` is fitted and all four repeats or
overlaps tried were already refused.

## 9. What Did Not Go Smoothly
The first full run was started before the bridge had been tested. It was stopped and started again.

## 10. Known Residuals
Exact repeats typed in Julia are fitted once.

## 11. Team Learning
A formula can change before the package sees it. Test the text route and the macro route separately.

## 12. Cross-Product Coverage
Covers: seven families in `mu`, Gaussian `sigma`, and the R bridge.
It does NOT cover, in the committed test: `sigma` terms in other families, other families in `mu` (they share the
parser), or two-response formulas (tried once).
