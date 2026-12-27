# Fixed Gaussian REML convergence on the two branches of DRModels.jl

## 1. Goal

Reproduce #1961 and check that the convergence report uses the restricted likelihood while a profile can still vary the mean.

## 2. Implemented

Wave 40 starts at `dc354601`. It already checks the restricted score in `convergence_info(fit)` and has no `src/r_interface.jl`. The new regression test runs this native route. On builds with the R interface it also calls `DRModels.R._curvature` and requests `rule=:drmtmb`.

On an isolated copy of the reported commit `3d8d607f`, I applied just the diagnostic changes from its successor `e9d9f3c7`. The check uses the retained restricted score and covariance for the fitted log-scale coefficients. The full ML objective remains callable for profiling.

## 3a. Decisions and Rejected Alternatives

I kept the candidate repair separate. Importing the whole R interface would change the public API and require editing files held by other PRs. I used the native `method=:REML` spelling on Wave 40 and the reported `REML=true` spelling on the candidate.

## 4. Files Touched

- `test/test_w40_issue_1961_reml_location_parity.jl`
- `docs/dev-log/check-log.d/2026-12-27-w40-1961-reml-location-parity.md`
- `docs/dev-log/after-task/2026-12-27-w40-1961-reml-location-parity.md`

The local run also produced `DRModels.jl-1961-3d8d607f.patch` for the candidate's `src/r_interface.jl` and `summary-DRModels.jl.md` in the Wave 40 logs. No package source changed on this branch.

## 5. Checks Run

Julia 1.13.5 on Studio, with one Julia thread and one OpenBLAS thread. With the test environment instantiated, run `julia --project=test test/test_w40_issue_1961_reml_location_parity.jl`.

| Build | New checks passed |
| --- | ---: |
| Wave 40 | 87/87 |
| Reported commit with the isolated repair | 99/99 |
| Successor as committed | 99/99 |

Six existing files passed 433/433 checks on Wave 40. They cover #1170, REML, location standard errors, convergence status, the #1208 fixture and `check_drm`.

| Mean with `sigma ~ z` | ML step in SE | REML step in SE | Largest absolute REML score | Smallest scale Hessian eigenvalue |
| --- | ---: | ---: | ---: | ---: |
| `y ~ x + f` | 0.125898 | 4.05e-16 | 9.10e-15 | 523.509 |
| `y ~ x` | 0.083490 | 1.80e-10 | 4.25e-9 | 541.473 |

The two restricted log likelihoods agreed with the pinned drmTMB `99bb72f65` outputs within 1.1e-12. A fresh drmTMB 0.9.0 run also reported convergence and positive curvature for both fits.

## 6. Tests of the Tests

Removing the patch restored four wrong steps and nine refusals by the public diagnostic guard. A deliberately stopped fit still failed the convergence check with the repair in place.

## 7a. Issue Ledger

Refs #1961. The repair applies to the original API candidate. The Wave 40 branch alone cannot close that issue. Active PRs cover the source files needed for #1992, #2000 and #2008.

## 8. Consistency Audit

The tests compare both objectives at a moved scale and mean, and check ML profile curves against their closed form. The changed paths are disjoint from the supplied PR list and the newer Wave 39 PR.

## 9. What Did Not Go Smoothly

The installed drmTMB library failed to load under R 4.6.2. The matching R 4.5.3 runtime loaded it and ran the fits.

## 10. Known Residuals

Only the targeted local checks ran. The orchestrator owns remote verification and publication.

## 11. Team Learning

**Memory receipt:** The DRM.jl project note and the cross-repo guidance on derivatives led to separate checks of the fitted objective and the ML profile. For the log-scale intercept, their scores differ by the number of mean coefficients.

**Golden Set:** The Gaussian REML examples in `memory_regression.py` concern recovery and scope. This comparison holds the estimates fixed and changes only the objective being evaluated.

## 12. Cross-Product Coverage

This covers fixed Gaussian ML and REML with constant and modelled scale. It does NOT cover structured or coupled REML, other families or the full package suite.
