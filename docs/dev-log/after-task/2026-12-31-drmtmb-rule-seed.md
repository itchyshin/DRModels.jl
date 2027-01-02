## 1. Goal

Reproduce drmTMB’s seeded quantile residuals and simulated responses on fitted rows.

## 2. Implemented

`residuals(fit; type=:quantile, rule=:drmtmb, seed=42, nsim=2)` uses seeds 42 and 43. `simulate(fit; rule=:drmtmb, seed=42, nsim=2)` continues the same stream into the second column. Both omit dropped responses and consume draws for rows with zero weight.

## 3a. Decisions and Rejected Alternatives

I interpreted “fit options” as keywords on the two methods used in the seeded examples. The candidate at `fde9f462c` defines each rule on its own method. A global switch in `drm` would change the fitting interface without a matching candidate implementation.

The count and Gamma samplers come from the MIT Julia candidate (`8a3bd6d4f` and `3f6d28ff4`). Only numerical outputs came from R.

## 4. Files Touched

- `src/gaussian_core.jl` and `src/drmtmb_draws.jl`
- `src/r_count_rng.jl` and `src/r_gamma_rng.jl`
- `test/test_drmtmb_rule_seed.jl` and `news/2138-drmtmb-rule-seed.md`
- `docs/dev-log/check-log.d/2026-12-31-drmtmb-rule-seed.md` and this report
- `PRBODY.md` stays outside the commit.

## 5. Checks Run

On Totoro, one core ran R 4.6.1 with `pkgload::load_all` on drmTMB 0.9.0, main `fe68249fe0a67e2e74edbbe062f3e7ac61174790`. The test records the fitted inputs and expected values. Each temporary clone was removed.

Julia 1.13.5 passed 198 checks with `JULIA_NUM_THREADS=1 julia --project=. -O1 -g0` across the new file, `test_simulate.jl`, `test_quantile_residuals_plugin.jl`, `test_issue_1600_simulate_positional.jl` and `test_issue_2086_binomial_simulate_missing.jl`.

## 6. Tests of the Tests

Before the port, the test called both methods and failed on unsupported keywords. The two-column Poisson fixture distinguishes restarting at seed 43 from continuing at the ninth draw of seed 42.

## 7a. Issue Ledger

Refs #2138. Shinichi’s approval is required before merging the API change.

## 8. Consistency Audit

The native tests exercise the existing vector, matrix and bivariate return types. The seeded checks compare both columns with R for small counts and verify that Julia’s default random stream stays unchanged.

## 9. What Did Not Go Smoothly

The report generator resolved a relative path in the shared workspace. I moved the template into this checkout and replaced its unrelated file list. The report validator passes here. The shared wrapper also checks unrelated book and workspace tasks, which remain open.

The first R process could not find `pkgload` under `--vanilla`. Setting `R_LIBS` to Totoro’s existing user library resolved it.

## 10. Known Residuals

The comparison covers selected datasets. Grouped checks use a Gamma model with a single random intercept. No full package run or release check was attempted.

## 11. Team Learning

Memory receipt: The project router found no manifest. The parity scorecard note prompted a check against the actual candidate commits. The project license rule limited R inputs to generated values.

Golden Set: This change does not affect memory retrieval. A test with an extra group observed only on a dropped row checks that the row consumes no group draw.

## 12. Cross-Product Coverage

Fixed-effect checks cover Gaussian, LogNormal, Poisson, Binomial, Gamma and NB2. The grouped Gamma fixture uses Laplace estimation. This work does NOT cover a constructor switch, other reporting methods, the JuliaCall bridge or the separate ledger fixes.
