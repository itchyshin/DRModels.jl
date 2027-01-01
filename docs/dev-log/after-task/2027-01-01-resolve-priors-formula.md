## 1. Goal

Catch a repeated random term before a prior preview can silently show one target.

## 2. Implemented

`DRModels.@formula` and the R bridge inspect the original right-hand side.
For example, `@formula(y ~ x + x + (1 | site))` works. Adding a second
`(1 | site)` raises an `ArgumentError`.

## 3a. Decisions and Rejected Alternatives

A check inside `drm_resolve_priors` would come too late. StatsModels has
already combined identical terms by then. The macro delegates valid formulas
to StatsModels in the caller's scope.

## 4. Files Touched

- `src/gaussian_core.jl` and `src/bridge.jl`
- `test/test_repeated_random_terms.jl`
- `docs/src/drmtmb-parity.md`
- `news/repeated-random-terms.md` and `news/2138-resolve-priors-formula.md`
- `docs/dev-log/check-log.d/2027-01-01-resolve-priors-formula.md`
- `docs/dev-log/after-task/2027-01-01-resolve-priors-formula.md`
- `PRBODY.md` (local only)

## 5. Checks Run

With Julia 1.13.5 and `JULIA_NUM_THREADS=1`, run
`julia --startup-file=no --project=. -O0 test/test_repeated_random_terms.jl`.
All 31 checks passed. The small fits gave three warnings about zero variance estimates.
With the same flags, `test/test_bridge_prior_v2_dispatch.jl` passed 99 checks.
I included `test/test_api_stability.jl` after four direct macro checks.
All four and the 230 API checks passed.

## 6. Tests of the Tests

On main at `d924c6710`, all four duplicate cases passed through without
an error. Both controls passed, including the prior preview with `x + x`.

## 7a. Issue Ledger

Refs #2138. The change covers the duplicate formula case for `drm_resolve_priors`.

## 8. Consistency Audit

The bridge still checks terms before translating R syntax. The historical
comparison retains its original counts. The new release note distinguishes
the two macros.

## 9. What Did Not Go Smoothly

StatsModels orders terms during construction. The test for a local function
and two distinct random terms checks their identities without assuming an order.

## 10. Known Residuals

Users who load both packages should qualify `DRModels.@formula`. PR #2182 edits
the same paragraph in `docs/src/priors.md` that describes the old limitation.
That paragraph still needs reconciliation before merging.

## 11. Team Learning

Memory receipt: The earlier limit in D-414 explains why the check has to run
before StatsModels receives the expression.

Golden Set: No numerical reference values apply to this syntax check.

## 12. Cross-Product Coverage

The tests cover ordinary, labelled and structured terms, including a scale
formula. This check does NOT cover a duplicate already lost in a formula
built directly with `StatsModels.@formula`. The full suite was not run.
