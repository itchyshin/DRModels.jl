# drmTMB-rule free counts for split q=4 likelihood metadata and criteria

## 1. Goal

Make the explicit `rule = :drmtmb` likelihood report and information criteria
(`AIC`, `BIC`, `AICc`) count free parameters on a split Gaussian four-axis fit,
excluding the four zero-pinned covariance coordinates. Keep native Julia
defaults on the storage width. Leave refs #2041 open.

## 2. Implemented

`dof`, `dof_residual`, `aic`, `bic`, and `aicc` take `rule = :native` or
`rule = :drmtmb`. The native default is unchanged: `k = length(fit.theta)`.
The drmTMB rule subtracts the pinned log-Cholesky coordinates recovered from
the stored formula (`_q4_block_lc_zero` via `_bivariate_q4_marker`). A
location/scale split with tags `loc/loc/sc/sc` pins indices `[3, 4, 6, 7]`, so
17 stored coordinates count as 13 free parameters. Full untagged blocks pin
nothing. `loglik` and `loglikelihood` accept the same `rule` and return the
same likelihood value; the matching count is `dof(fit; rule = :drmtmb)`.

Current `main` did not yet expose `rule` on these accessors. This slice adds
that keyword with a native default. It does not change `anova` (refs #2042)
or the information-criterion convergence-warning path (refs #2040).

Perspective: **Fisher** (inference / information criteria) and **Hopper**
(drmTMB parity surface). Shannon coordinated. No subagents running.

## 3a. Decisions and Rejected Alternatives

The free count is recovered from the stored formula rather than by counting
near-zero theta entries, so a full block that happens to estimate a small
covariance is not treated as pinned. Native `dof(fit)` stays on storage width
so existing Julia callers and the R bridge (`"df" => dof(fit)`) do not change.

## 4. Files Touched

- `src/gaussian_core.jl`
- `src/summary.jl`
- `src/comparison.jl`
- `test/test_issue_2041_drmtmb_free_counts.jl`
- `news/2041-drmtmb-free-counts.md`
- `docs/dev-log/check-log.d/2026-12-28-issue-2041-drmtmb-free-counts.md`
- `docs/dev-log/after-task/2026-12-28-issue-2041-drmtmb-free-counts.md`

## 5. Checks Run

All runs used Julia 1.11.6 and `OPENBLAS_NUM_THREADS=1`. Full `Pkg.test()` was
not run.

- `test/test_issue_2041_drmtmb_free_counts.jl`: 121 passed
  (univariate native 20, split phylo 27, full phylo 25, split relmat 25,
  full relmat 24)
- `test/test_aic_bic.jl`: 7 passed
- `test/test_cov_1124d_infocrit.jl`: 11 passed
- `test/test_comparison.jl`: 12 passed
- `test/test_sentinel_fit_level.jl`: 18 passed
- `test/test_nobs_bic_prior_weights.jl`: 10 passed

The regression file checks native storage-width AIC/BIC/AICc, drmTMB free
counts 13 vs 17 on split phylo and relmat 216-row fixtures, and 17 vs 17 on
full blocks. The issue's published AIC 638.6145317 / BIC 682.4931510 figures
were not re-measured: `test/fixtures/r_interface/bridge_corpairs_input.tsv`
is not in this checkout.

## 6. Tests of the Tests

Before the implementation, the new file failed with
`MethodError: no method matching dof(::DrmFit{Gaussian}; rule::Symbol)` (and
the same for `dof_residual`, `loglik`, `loglikelihood`, `aic`, `bic`, `aicc`).
After the change the same file passes, including the assertion that split
drmTMB AIC/BIC/AICc differ from the native storage-width values.

## 7a. Issue Ledger

refs #2041 — leaves #2041 open. refs #2040 and refs #2042 are out of scope.

## 8. Consistency Audit

Rose: native defaults still match `length(fit.theta)`. The drmTMB rule uses
the same pin list the q=4 fitter already stores. No drmTMB GPL source was
copied. No published engine baseline was changed.

## 9. What Did Not Go Smoothly

The 216-row q=4 fits in the new regression file returned finite likelihoods
and the expected counts, and several of those fits also emitted the existing
`not_converged` / `degenerate` inspection warnings. Count checks do not depend
on that verdict. The warning-path mismatch is refs #2040.

## 10. Known Residuals

`anova(...; rule = :drmtmb)` still orders fits by storage width (refs #2042).
Information-criterion warnings still use the native convergence verdict
(refs #2040). The original issue fixture numbers were not replayed here.

## 11. Team Learning

When a working vector stores pinned coordinates, every reporting rule that
claims a drmTMB parameter count has to use the free count, including AIC,
BIC, and AICc, not only `dof_residual`.

## 12. Cross-Product Coverage

Covers Gaussian bivariate q=4 phylo and relmat, full versus split blocks, and
native univariate AIC/BIC/AICc. It does not cover animal/spatial q=4, REML
ANOVA, or the convergence-warning rule.
