# PROVENANCE — interior spatial NB2 fixture

Generated outputs only (responses, coordinates, drmTMB numeric fit). No drmTMB source is included.

| item | value |
|---|---|
| seed | `20261205` |
| design | 24 sites, 12 rows each (288). Coordinates `runif` on `[0, 10]^2`. Kernel `K = exp(-D / median(D>0)) + 1e-6 I`, the fixed-range kernel both packages fit from `coords`. `u ~ N(0, 1.15^2 K)`, `eta = 0.2 + 0.45 x + u[site]`, `ynb ~ NB2(mu = exp(eta), size = 5)`. |
| why this design | Scorecard row `sp_nbinom2` uses the shared `spatial.csv` (40 sites, 3 rows, true SD 0.6, size 2). On that file the fitted spatial SD sits on the zero boundary (R about `1e-5`, Julia about `2e-4`), both fits non-converged, so `coef:sd:site` and `se:sd:site` are not identified (Codex verdict (b), #1689 / #959). This file is a separate interior fixture: the fitted SD is about 0.925. |
| R | 4.3.3 (2024-02-29) |
| drmTMB | 0.9.0, git `8d950ba76517d6edf189fdf96404626fcf546e21` (clone of `itchyshin/drmTMB` `main`, not vendored) |
| TMB | 1.9.10, `TMB::openmp(1)` |
| Julia (check fit) | 1.11.7 |
| DRModels.jl | `ffe6b6f33d7076e07797a1c5d5d850d9572fd11d` (`main` when the reference was recorded) |
| threads | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` |
| command | `Rscript test/fixtures/parity_1205_sp_nbinom2/ref_parity_1205_sp_nbinom2.R` |
| R call | `drmTMB(bf(ynb ~ x + spatial(1 \| site, coords = co), sigma ~ 1), family = nbinom2(), data = d)` |
| Julia call | `drm(bf(@formula(ynb ~ x + spatial(1 \| site)), @formula(sigma ~ 1)), NegBinomial2(); data = d, coords = coords)` with `coords` a `Dict` of site label to `[lon, lat]` |
| tolerance | scorecard rule, not loosened: `\|a-b\| <= 1e-6 + 1e-4*max(\|a\|,\|b\|)` on coefficients, SEs (SD compared on the response scale, `exp(log SD)` and `SD * se(log SD)`), and Laplace logLik. `is_converged` must be true on both sides. |

`data.csv` and `coords.csv` are the files both fits read. `reference_drmtmb.csv` is the drmTMB summary on those files (`sd:site` is `sd:mu:spatial(1 | site)`).
