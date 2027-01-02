# corpairs filters and profile intervals parity

## 1. Goal

Add `drmTMB`-compatible table filters (`level`, `group`, `block`, `class` with location aliases) and opt-in profile-likelihood confidence intervals (`conf_int = true`, `conf_level`, `method = :profile`) to `corpairs(fit; format = :table, ...)`, addressing the `corpairs` and `corpairs.drmTMB` partial rows (lines 24 and 109) of the R-to-Julia API map (`drm-function-map.tsv`, PR #2219). Refs #2138, #1962.

## 2. Implemented

- Extended `corpairs(fit::DrmFit; format = :default, level = nothing, group = nothing, block = nothing, class = nothing, conf_int = false, conf_level = 0.95, method = :profile)` in `src/gaussian_core.jl`.
- Preserved `corpairs(fit)` (`format = :default`) and the 22-column `format = :table, conf_int = false` return completely unchanged.
- Added validation refusing table-only filter/interval options with `format = :default`, non-`:profile` interval methods, invalid `conf_level` (including `Bool` or out of `(0, 1)`), and non-string/symbol filter inputs.
- Implemented `_corpairs_filter_set` and `_corpairs_filter_table` supporting single `String`/`Symbol` or collections plus drmTMB location aliases (`location-location`, `location-scale`, `location-slope`).
- Implemented `_corpairs_attach_profile_ci` returning drmTMB's exact 27-column schema (`profile_target`, `conf.low`, `conf.high`, `conf.level`, `conf.method`) when `conf_int = true`:
  - Constant residual `rho12`: delegates to `profile_result(fit; level = conf_level, parm = :rho12)` and back-transforms through `0.999999 * tanh(eta)`.
  - Varying residual `rho12`: reports `conf.status = "derived_interval_unavailable"`, `interval_source = "not_available"`, `NaN` bounds, and `missing` target/method.
  - Univariate Gaussian correlated `(1 + x | g)` blocks: profiles the natural correlation directly against `fit.nll` via `_corpairs_profile_group_cor` (reparameterizing `(log L11, log L22, L21)` with free `(log_sd1, log_sd2)` at fixed `rho`, or using the direct correlation coordinate when present) and sets `profile_target = "cor:mu:<parameter>"`.

## 3. Decisions and Rejected Alternatives

- Required explicit `format = :table` when passing filter or interval keywords so `corpairs(fit)` never changes return type unexpectedly.
- Used a safeguarded secant-bisection root finder on the profile deviance to avoid introducing new module-level dependencies.
- Did not copy `docs/src/assets/drm-function-map.tsv` from open PR #2219 onto this branch.

## 4. Files Touched

- `src/gaussian_core.jl`
- `test/test_corpairs_filters_profile_drmtmb.jl`
- `news/2138-corpairs-filters-profile.md`
- `docs/dev-log/check-log.d/2027-01-02-2138-corpairs-filters-profile.md`
- `docs/dev-log/after-task/2027-01-02-2138-corpairs-filters-profile.md`

## 5. Checks Run

- R reference fits on Totoro (`drmTMB 0.9.0`, R 4.6.1, `OPENBLAS_NUM_THREADS=1`):
  - Gaussian `(1 + x | g)` Issue #1962 fixture: `conf.level = 0.90` `[0.209133816427829, 0.813419488288831]`, `conf.level = 0.95` `[0.121787176737, 0.842333612198]`, `profile_target = "cor:mu:cor((Intercept),x | g)"`.
  - Bivariate Gaussian constant `rho12 ~ 1` (`conf.level = 0.95`): `[0.294147988105, 0.579620242696]`, `profile_target = "rho12"`.
  - Bivariate Gaussian varying `rho12 ~ x`: `conf.status = "derived_interval_unavailable"`, `interval_source = "not_available"`.
- TDD RED on Totoro Julia 1.10.12 (`OPENBLAS_NUM_THREADS=1`, `JULIA_NUM_THREADS=1`): `test/test_corpairs_filters_profile_drmtmb.jl` failed with 2 pass / 6 fail / 3 error (`MethodError` on new keywords).
- TDD GREEN on Totoro Julia 1.10.12: `test/test_corpairs_filters_profile_drmtmb.jl` (62/0/0, 82.15s), `test/test_corpairs_group_slope_1962.jl` (89/0/0, 17.23s), `test/test_corpairs.jl` (10/0/0, 2.45s), `test/test_w16_corpairs_two_flags.jl` (12/0/0, 0.22s); total 173/0/0 in 102.12s.

## 6. Tests of the Tests

Verified TDD RED before editing `src/gaussian_core.jl`, exact 22-column and 27-column schemas (including 0-row filtered tables), drmTMB profile endpoints to `atol = 2e-4`, labelled block preservation, location-class aliases, and negative controls for invalid arguments.

## 7. Issue Ledger

Refs #2138, #1962. API map rows: `drm-function-map.tsv` lines 24 (`corpairs`, `partial`) and 109 (`corpairs.drmTMB`, `partial`).

## 8. Consistency Audit

Confirmed `corpairs(fit)` default and existing `test_corpairs.jl`, `test_corpairs_group_slope_1962.jl`, and `test_w16_corpairs_two_flags.jl` pass without modification.

## 9. What Did Not Go Smoothly

None.

## 10. Known Residuals

- Structured q=4 (`phylo`/`animal`/`relmat`/`spatial`) and coupled `mu`/`sigma` rows in `_corpairs_table` remain out of scope for this slice and still receive explicit `"derived_interval_unavailable"` when not profiled.
- API map file `docs/src/assets/drm-function-map.tsv` is still in open PR #2219 and should be refreshed after #2219 and this branch merge.

## 11. Scope Boundary

Covers `corpairs(fit; format = :table, ...)` filtering (`level`, `group`, `block`, `class`), location-class aliases, and opt-in profile confidence intervals for constant residual `rho12` and univariate Gaussian correlated `(1 + x | g)` blocks. Does not alter `corpairs(fit)` default output or `plot_corpairs`.
