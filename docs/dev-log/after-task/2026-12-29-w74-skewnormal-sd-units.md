# SkewNormal fits with an explicit group SD, 29 December 2026

## 1. Goal

Recover the same fit when the response units change in [#2049](https://github.com/itchyshin/DRModels.jl/issues/2049). With an explicit group SD, Julia refused the example's residual-scale formula. A separate random-slope fit stopped near zero skewness and lost 1.64 log-likelihood units.

## 2. Implemented

The fit rescales the mean design and works in residual SDs. It removes the fitted group intercept or slope from the starting residuals before choosing the sign of the skewness parameter. The fitted covariance, group modes and likelihood all return to the original units.

For the issue's example, use the following formula with its data.

```julia
using DRModels
f = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1 + x),
       @formula(nu ~ 1), @formula(sd(g) ~ 1))
fit = drm(f, SkewNormal(); data, nAGQ = 1)
```

## 3a. Decisions and Rejected Alternatives

I used one quadrature node for the comparison with R because both then use the Laplace approximation. Nine nodes test the effect of changing units within Julia. When a scale formula has no intercept, a fixed offset preserves its constraint. Adding an intercept would change the model.

## 4. Files Touched

- `src/skewnormal.jl` and `test/test_w74_skewnormal_sd_units.jl`
- `test/fixtures/w74_skewnormal_sd/` with `generate.R`, `data.tsv`, `reference.tsv` and `provenance.toml`
- `news/w74-skewnormal-sd-units.md`, `docs/dev-log/check-log.d/2026-12-29-w74-skewnormal-sd-units.md` and this report

## 5. Checks Run

- R 4.6.2 and drmTMB 0.9.0, code hash `44753e3acb76b4bb` (prefix). Two runs of the generator gave identical reference rows for nine fits. The original 300-row example at `1e-4` gave 2534.8742816343 in R and 2534.8742816358 in Julia.
- Julia 1.13.5, four threads, one BLAS thread. `DRM_TEST_SHARD=1098/1111 julia --check-bounds=yes test/runtests.jl` selected the new test. 667 checks passed plus 15 package checks. The separate JET check was skipped because JET was unavailable.
- Ten neighboring files passed 519 checks with bounds checking enabled. They cover skew-normal fits and restarts, convergence, response scaling, singular quadrature, group SD restrictions and test discovery.

## 6. Tests of the Tests

The first regression run on `8928f7e` had 67 failures and one error. At nine nodes, multiplying the response by a million changed the adjusted log likelihood from -232.6532 to -361.8522. Omitting the slant formula raised a key error. A separate run reproduced the rejection of `sigma ~ 1 + x`.

## 7a. Issue Ledger

This change addresses the explicit `sd(g)` case of #2049. [PR #2056](https://github.com/itchyshin/DRModels.jl/pull/2056) covers the ordinary call without an SD formula. It uses a different solver.

## 8. Consistency Audit

The tests check both axes of the covariance, the score away from the optimum, the conditional mode equation, and predictions in group order. A fit on a worker thread uses that thread's modes. Tests also check implicit intercepts and reject random effects and offsets on the residual scale.

## 9. What Did Not Go Smoothly

The first revision failed a line search when the mean predictor was multiplied by 100,000. Scaling the design columns fixed it. With Julia's default bounds settings, the fixed-effect restart check at `test/test_skewnormal_restarts.jl:154` failed on the original code and the first revision. It passed with `--check-bounds=yes`.

Tighter R optimizer tolerances triggered a singular convergence warning. The references use the default settings. At `1e-6` the R slope fit changed its slant slightly when reading rounded inputs. The generator now preserves 17 significant digits. The nine fits agreed to within 5e-5 standard errors per coefficient. Log likelihoods agreed within 1e-7 at the R estimates and at each engine’s optimum.

## 10. Known Residuals

At `1e-8` the covariance condition number can exceed 1e18. Cholesky succeeds but a tiny eigenvalue can round negative, leading the shared diagnostic to report `:degenerate`. That diagnostic remains unchanged. The full suite includes protected files and was outside this run.

## 11. Team Learning

Check the score at a moved point. The change in a log likelihood under unit conversion is a constant, but the mean derivatives also need the inverse unit conversion. Testing only at the maximum would compare two scores near zero.

## 12. Cross-Product Coverage

The comparison covers one Gaussian random coefficient in a skew-normal mean, constant or predictor-dependent SD, and fixed residual-scale predictors. It does NOT cover correlated effects, structured effects, varying slant, or the solver used without `sd(g)`.
