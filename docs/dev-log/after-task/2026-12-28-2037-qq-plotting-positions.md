# Keep R plotting positions when nonfinite Q–Q residuals are omitted (refs #2037)

## What changed

`qq_data`, `worm_data`, `qq_plot` and `worm_plot` now take `rule = :native | :drmtmb`.
The default remains native Julia ranking: drop every nonfinite quantile residual,
then assign `ppoints` on the remaining finite sample. The explicit drmTMB rule
ranks infinite residuals with the rest of the sample, assigns theoretical
coordinates on that full ranked length, and then applies the same finite mask to
the plot coordinates. NaN residuals have no rank under `:drmtmb`, matching R
`sort()`.

This slice does not change Gaussian quantile-residual arithmetic. On current
`main`, the intercept-only Gaussian fit to 400 standard-normal quantiles plus
`16` and `-16` returns a finite residual of about `10.63` for the positive
extreme, so both rules keep all 402 points. The ranking contract is pinned on a
402-vector whose last value is `Inf`: `:drmtmb` then displays a largest
theoretical coordinate of `2.67546`, while native finite-first ranking of the
401 remaining values displays `3.02410`.

## Verification

Reproduction on `origin/main` (`05c664577`):

- `qq_data(fit; rule=:drmtmb)` was not accepted.
- `_quantile_residual_qq_data` filtered `isfinite` before `_ppoints`.
- The issue Gaussian fit produced 402 finite residuals; `qq_data` length 402;
  largest theoretical coordinate `3.0248502996176825`.

After the change, targeted tests with `OPENBLAS_NUM_THREADS=1`:

- `test/test_2037_qq_plotting_positions.jl`: 47 pass; rendered-plot block skipped
  without Makie.
- The same file with CairoMakie and AlgebraOfGraphics: 47 pass plus 8 rendered
  Q–Q and worm plot position checks.
- `test/test_visualization.jl`: 60 pass.
- `test/test_makie_ext_stub.jl`: 11 pass.
- `test/test_cov_1125n10_makie_recipes.jl`: 1 pass, 1 broken skip without Makie.

Full `Pkg.test()` was not run. This PR leaves #2037 open.

## Rose audit

Claim vs evidence: the drmTMB ranking rule is implemented and tested on residual
vectors that contain `Inf` / `NaN`. The issue's Gaussian fit does not currently
produce an infinite Julia quantile residual, so the 401-point `2.67546` figure
is demonstrated on the ranking helper, not on that fit's live residuals. Scope
is the plotting-position rule only. No drmTMB GPL source was vendored.
