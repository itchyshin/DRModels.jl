# After-task report: `objective_at` with `sd:`, `cor:`, and `phylo_sd:` labels (Refs #2138)

## Summary

Extended `objective_at(fit, at)` in `src/objective_at.jl` to accept `drmTMB`'s public random-effect label vocabulary on the natural scale: `sd:<dpar>:<term>` (positive standard deviation), `cor:<dpar>:<term>` (correlation strictly in `(-1, 1)`), and `phylo_sd:<axis>` (positive standard deviation for a single structured intercept). Correlated random-slope `:recov` updates (`sd:mu:(1 + x | g):(Intercept)`, `sd:mu:(1 + x | g):x`, `cor:mu:cor((Intercept),x | g)`) are decoded and re-encoded simultaneously so updates are independent of dictionary iteration order. Under `method = :REML`, `fixef:mu:*` labels remain refused while `sd:mu:*` labels evaluate the restricted likelihood with GLS mean recomputation.

API map rows cited: `docs/src/assets/drm-function-map.tsv` rows 56 (`objective_at`) and 149 (`objective_at.drmTMB`), both currently `partial` on open PR #2219 (not yet merged on `origin/main` `1ca61cb6a`).

## TDD and Verification (Totoro, Julia 1.10.12, 1 core, `OPENBLAS_NUM_THREADS=1`)

- Reference oracle: live `drmTMB 0.9.0` on Totoro (`R 4.6.1`, deterministic 72-row dataset).
- TDD RED on `origin/main`: `test_2138_objective_at_sd_cor.jl` failed with 14 pass / 18 errors (`ArgumentError: objective_at: unsupported label ...`).
- TDD GREEN after fix:
  - `test/test_2138_objective_at_sd_cor.jl`: 37/37 pass (122.9s)
  - `test/test_objective_at.jl`: 45/45 pass (60.0s)
  - `test/test_reml_objective_at.jl`: 5/5 pass (20.8s)
  - `test/test_bridge_objective_at.jl`: 24/24 pass (37.4s)
  - `test/test_objective_at_provenance_parity.jl`: 1,787/1,787 pass (69.9s)
  - Total across those 5 suites: 1,898/1,898 pass, 0 fail, 0 error, 311.0s.
  - Note on `test/test_2008_coupled_reml_objective_at.jl` (15.5s): 9/10 pass; every `objective_at` assertion passed, while line 45 (the test's own hand-rolled Newton loop on `F(w)` prior to calling `objective_at`) stopped at `4.516e-8` vs `< 1e-8` on Julia 1.10.12.

## Scope and Rose Audit

- Scope covered: `sd:` (ordinary intercepts, crossed intercepts, correlated slopes, `sigma` intercepts, coupled `(1 | p | g)` intercepts), `cor:` (correlated slopes `cor((Intercept),x | g)`), and `phylo_sd:mu` (single structured mean intercept) on ML and Gaussian REML fits.
- Scope NOT covered: `phylo_cor:` / `phylo_theta:` on dense `q >= 2` bivariate phylogenetic blocks, `sd:` / `cor:` on `DrmJointFit`, duplicate-label detection (tracked in open PR #1915), and full package `Pkg.test()`.
- License boundary: fresh MIT Julia code; no `drmTMB` GPL source vendored.
