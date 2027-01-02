# associate_pairs drmTMB parity

## 1. Goal

Align `associate_pairs()` and `PairAssociation` with `drmTMB::associate_pairs()` on positional invocation, standard post-fit accessors (`nobs`, `loglik`, `loglikelihood`, `coef`, `coefnames`, `fitted`), explicit `drmTMB`-matching refusals (`update`, `rho12`, `corpairs`, `residuals`, `sigma`), and five-class numerical parity, addressing the `associate_pairs` partial row (line 4) of the R-to-Julia API map (`drm-function-map.tsv`, PR #2219). Refs #2138.

## 2. Implemented

- Added positional `associate_pairs(fit_1::DrmFit, fit_2::DrmFit, kernel, association = nothing; marginal = :LA)` in `src/associate_pairs.jl` forwarding to the keyword method.
- Stored `fitted_1` and `fitted_2` vectors (in `(fit_1, fit_2)` order) inside `PairAssociation.components` across all five reviewed pair classes without changing `PairAssociation`'s positional struct fields.
- Added `nobs`, `loglik`, `loglikelihood`, `coef`, `coefnames`, and `fitted` (`n x 2` `Matrix{Float64}` matching `drmTMB::fitted()`) for `PairAssociation`.
- Added explicit `ArgumentError` refusals on `PairAssociation` for `update`, `rho12`, `corpairs`, `residuals`, and `sigma`, matching `drmTMB`'s documented unsupported-method refusals.
- Kept all edits strictly above `biv_associate` (lines 125-767 of `src/associate_pairs.jl`) so sibling `antigravity/biv-associate-0102` merges without conflict.

## 3. Decisions and Rejected Alternatives

- Preserved `PairAssociation`'s existing struct layout and fields so all existing callers and constructors remain untouched.
- Deferred varying `association` formulas on `Bernoulli x NB2` as an owner design decision (requires deciding whether `associate_pairs` takes a `data` keyword and how `association()` returns multi-coefficient results).
- Did not copy `docs/src/assets/drm-function-map.tsv` from open PR #2219 onto this branch.

## 4. Files Touched

- `src/associate_pairs.jl`
- `test/test_associate_pairs_drmtmb.jl`
- `news/2138-associate-pairs.md`
- `docs/dev-log/check-log.d/2027-01-02-2138-associate-pairs.md`
- `docs/dev-log/after-task/2027-01-02-2138-associate-pairs.md`

## 5. Checks Run

- R reference fits on Totoro (`drmTMB 0.9.0`, R 4.6.1, `OPENBLAS_NUM_THREADS=1`): deterministic 160-row dataset across all five reviewed pair classes (`G_B`, `G_NB2`, `B_B`, `B_NB2`, `NB2_NB2`), `fitted()` head values, and refusal messages for `update`, `rho12`, `corpairs`, `residuals`, and `sigma`.
- TDD RED on Totoro Julia 1.10.12 (`OPENBLAS_NUM_THREADS=1`, `JULIA_NUM_THREADS=1`): `test/test_associate_pairs_drmtmb.jl` failed with 0 pass / 0 fail / 3 error (`MethodError` on positional `associate_pairs`).
- TDD GREEN on Totoro Julia 1.10.12: `test/test_associate_pairs_drmtmb.jl` (42/0/0, 53.71s), `test/test_associate_pairs.jl` (53/0/0, 29.39s), `test/test_assoc_intercept_1971.jl` (14/0/0, 0.49s), `test/test_assoc_bernoulli_threshold_tail.jl` (9/0/0, 0.19s), `test/test_assoc_multistart_box.jl` (20/0/0, 2.97s); total 138/0/0 in 86.79s.

## 6. Tests of the Tests

Verified TDD RED before editing `src/associate_pairs.jl`, five-class `eta`, `alpha`, and `loglik` agreement within `1e-5` against `drmTMB 0.9.0`, `fitted()` value and reversed-margin column order parity, non-aliasing `coef()`, and all five explicit `ArgumentError` refusals.

## 7. Issue Ledger

Refs #2138. API map row: `drm-function-map.tsv` line 4 (`associate_pairs`, `partial`).

## 8. Consistency Audit

Verified existing `associate_pairs` suites pass without modification and checked `git merge-tree` cleanliness against `antigravity/biv-associate-0102`.

## 9. What Did Not Go Smoothly

None.

## 10. Known Residuals

- Varying `association` formulas on `Bernoulli x NB2` remain deferred pending owner decision on multi-coefficient `PairAssociation` / `association()` shape.
- Two-stage Godambe `vcov`/`confint`/`predict`/`simulate` on `PairAssociation` remain separate future scope (currently conditional uncertainty is documented on `association()`).
- API map file `docs/src/assets/drm-function-map.tsv` is still in open PR #2219.

## 11. Scope Boundary

Covers `associate_pairs()` positional invocation, `PairAssociation` post-fit accessors (`nobs`, `loglik`, `loglikelihood`, `coef`, `coefnames`, `fitted`), explicit refusals (`update`, `rho12`, `corpairs`, `residuals`, `sigma`), and five-class numerical parity. Does not alter `biv_associate()` or `PairAssociation`'s struct fields.
