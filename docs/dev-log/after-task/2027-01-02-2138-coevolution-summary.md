# coevolution_summary drmTMB parity

## 1. Goal

Add opt-in `rule = :drmtmb` reporting to `coevolution_summary()` for `drmTMB` parity on q=4 bivariate Gaussian coevolution fits, addressing the `coevolution_summary` partial row (line 18) of the R-to-Julia API map (`drm-function-map.tsv`, PR #2219). Refs #2138, #2039.

## 2. Implemented

- Extended `coevolution_summary(fit::DrmFit; rule = :native)` in `src/coevo_accessors.jl`.
- Preserved `rule = :native` with identical return types and raw fitted-scale values.
- Added `rule = :drmtmb` backed by `_coevo_summary_drmtmb_sigma(fit)`:
  - Validates `rule in (:native, :drmtmb)`, four-axis bivariate `Gaussian` fit, and `drmTMB` block layout (single shared block or separate `mu1/mu2` and `sigma1/sigma2` blocks; refuses split-by-trait layouts).
  - For `phylo` fits, verifies ultrametricity within `sqrt(eps(Float64)) * height` and scales `cov`, `variance`, and `covariance` by `height` and `sd` by `sqrt(height)` without mutating `fit.ranef.Sigma_a`.
  - Leaves `cor` and `correlation` invariant and preserves fitted scale for `relmat`, `animal`, and `spatial` providers.
  - Returns `NamedTuple`s for `variance`, `sd` (keyed by axis) and `correlation`, `covariance` (keyed by `Symbol("from:to")`).
- Left `coevolution_vc` untouched so PR #2203 merges without conflict.

## 3. Decisions and Rejected Alternatives

- Kept `rule = :native` as the default to avoid changing existing Julia caller return types or scales.
- Kept `_coevo_summary_drmtmb_sigma` private below `coevolution_summary` rather than editing `coevolution_vc`, avoiding merge conflicts with open PR #2203.
- Did not copy `docs/src/assets/drm-function-map.tsv` onto this branch because PR #2219 is still open on GitHub.

## 4. Files Touched

- `src/coevo_accessors.jl`
- `test/test_coevolution_summary_drmtmb.jl`
- `news/2138-coevolution-summary.md`
- `docs/dev-log/check-log.d/2027-01-02-2138-coevolution-summary.md`
- `docs/dev-log/after-task/2027-01-02-2138-coevolution-summary.md`

## 5. Checks Run

- R reference fits on Totoro (`drmTMB 0.9.0`, R 4.6.1, `OPENBLAS_NUM_THREADS=1`): full q=4 `phylo` at height 2 and height 4 (identical to 12 decimal places), block-diagonal q=4 `phylo`, and `relmat(K = ape::vcv(tree, corr = TRUE))`.
- TDD RED on Totoro Julia 1.10.12 (`OPENBLAS_NUM_THREADS=1`, `JULIA_NUM_THREADS=1`): `test/test_coevolution_summary_drmtmb.jl` failed with `MethodError: no method matching coevolution_summary(::DrmFit{Gaussian}; rule::Symbol)`.
- TDD GREEN on Totoro Julia 1.10.12: `test/test_coevolution_summary_drmtmb.jl` (412/0/0, 39.23s), `test/test_coevo_accessors.jl` (51/0/0, 6.70s), `test/test_associate_corpairs_coevolution_parity.jl` (222/0/0, 36.35s); total 685/0/0 in 82.31s.

## 6. Tests of the Tests

Verified TDD RED before editing `src/coevo_accessors.jl`, exact 1e-11 algebraic parity at the reconstructed R optimum, invariance between tree heights 2 and 4, non-mutation of `fit.ranef.Sigma_a`, and negative controls for split-by-trait layouts, non-ultrametric trees (1e-7 spread), `LogNormal`, and invalid `rule` values.

## 7. Issue Ledger

Refs #2138, #2039. API map row: `drm-function-map.tsv` line 18 (`coevolution_summary`, `partial`).

## 8. Consistency Audit

Checked `coevolution_summary(fit; rule = :drmtmb)` against `coevolution_summary(fit)` (native), `coevolution_cor(fit)`, and `drmTMB::coevolution_summary()`. Confirmed zero overlap with PR #2203.

## 9. What Did Not Go Smoothly

None during implementation; initial R probe script passed an expression `2.5 * K` inside `relmat()`, which `drmTMB` rejects by design.

## 10. Known Residuals

- Point estimates only (matching `drmTMB::coevolution_summary()`).
- API map file `docs/src/assets/drm-function-map.tsv` is still in open PR #2219 and should be updated from `partial` to `done` after #2219 and this branch merge.

## 11. Scope Boundary

Covers four-axis bivariate Gaussian q=4 `phylo`, `relmat`, `animal`, and `spatial` point summaries under `rule = :drmtmb`. Does not alter `coevolution_vc`, `coevolution_cor`, optimizer defaults, or non-Gaussian fits.
