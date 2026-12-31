## 1. Goal

Match `chibar_pvalue` on DRModels.jl main `b0c2672a1` to drmTMB main `fe68249fe`.

## 2. Implemented

Scalar and array calls share the same tail calculation. The function checks the order before processing any statistics, even for empty input.

## 3a. Decisions and Rejected Alternatives

R returned four values without dimensions for a two-by-two matrix. Julia follows that column order. The test treats Julia `missing` as R's numeric `NA` and checks `NaN` separately.

## 4. Files Touched

- `src/chibar.jl`
- `test/test_chibar_pvalue_parity.jl`
- `news/2138-chibar-pvalue.md`
- `docs/dev-log/check-log.d/2026-12-31-chibar-pvalue.md`
- `docs/dev-log/after-task/2026-12-31-chibar-pvalue.md`
- `PRBODY.md` (local only)

## 5. Checks Run

On Totoro, one core ran R 4.6.1 with `pkgload::load_all(".", compile = FALSE)`. The run took 20 seconds including checkout and cleanup.

With `JULIA_NUM_THREADS=1 julia --project=.`, Julia 1.13.5 passed 141/141 checks in 99 seconds across the new file, `test_chibar.jl`, `test_coverage_chibar_lrt_q2.jl` and `test_cov_1125x3_chibar.jl`.

## 6. Tests of the Tests

Both vector calls raised `MethodError` on main. At statistic 100 the smaller R tail is about 7.62e-24. Checking each value with zero absolute tolerance catches a spurious zero.

## 7a. Issue Ledger

Refs #2138. Draft #1934 overlaps this function and preserves matrix shape. These changes stay separate.

## 8. Consistency Audit

The existing scalar tests still match the mixture formulas exactly. The callers in `comparison.jl` and `lrt_boundary` still pass scalar statistics.

## 9. What Did Not Go Smoothly

Totoro needed an explicit R library path. The package loader warned about the uncompiled library. This function uses only R and its distribution functions. Both temporary clones were removed.

## 10. Known Residuals

The existing fitted examples warned about singular Hessians and variance boundaries, including the Poisson limit. The reference values require no model fit.

## 11. Team Learning

Memory receipt: No DRModels.jl manifest was available. The branch check prompted verification of both main revisions and the overlapping draft.

Golden Set: No prior failure case was needed. The new test records the R inputs and outputs directly.

## 12. Cross-Product Coverage

The comparison covers both mixture orders, boundaries, extreme tails, arrays and missing values. It does NOT cover other tracker entries or the full package suite.
