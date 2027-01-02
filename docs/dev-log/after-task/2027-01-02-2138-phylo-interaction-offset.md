# After-task report: `phylo_interaction` with `offset(...)` (Refs #2138)

## Summary

Enabled `offset(...)` on the mean formula of `phylo_interaction` fits across Gaussian (constant `sigma`, varying `sigma ~ z`, and slope `phylo_interaction(0 + x | host:partner)`), Poisson, and NegBinomial2 (`src/phylo_interaction.jl`). Threaded optional `offset = nothing` through `_fit_poisson_relmat_laplace`, `_fit_poisson_general_laplace`, `_fit_nb2_relmat_laplace`, and `_fit_general_mean_laplace_nuisance` (`src/sparse_laplace_glmm.jl`), reusing the existing offset support in `_poisson_phylo_laplace_fg` and `_phylo_mean_laplace_nuisance_fg`. Offsets on `sigma` remain refused.

API map row cited: `docs/src/assets/drm-function-map.tsv` row 58 (`phylo_interaction`, currently `partial` on open PR #2219, not yet merged on `origin/main` `1ca61cb6a`).

## TDD and Verification (Totoro, Julia 1.10.12, 1 core, `OPENBLAS_NUM_THREADS=1`)

- Reference oracle: live `drmTMB 0.9.0` on Totoro (`R 4.6.1`, deterministic 80-row balanced 4x4 two-tree fixture).
- TDD RED on `origin/main`: `test_2138_phylo_interaction_offset.jl` failed with 1 pass / 5 errors (`ArgumentError: phylo_interaction does not support offsets`).
- TDD GREEN after fix:
  - `test/test_2138_phylo_interaction_offset.jl`: 35/35 pass (84.4s)
  - `test/test_w64_phylo_interaction.jl`: 186/186 pass (25.1s)
  - `test/test_phylo_interaction.jl`: 69/69 pass (4.5s)
  - `test/test_w30_phylo_interaction_parity.jl`: 2/2 pass (0.1s)
  - Total: 292/292 pass, 0 fail, 0 error, 114.3s.

## Scope and Rose Audit

- Scope covered: Gaussian (intercept, `sigma ~ z`, slope), Poisson, and NegBinomial2 `phylo_interaction` fits with `offset(...)` on `mu`, including `fitted(fit)` and `predict(fit, newdata)`.
- Scope NOT covered: observation `weights` on `phylo_interaction`, `sigma`-side `phylo_interaction` random effects (e.g. NB2 `sigma ~ 1 + phylo_interaction(...)`), Gaussian REML (refused in both `drmTMB` and `DRModels.jl`), and full package `Pkg.test()`.
- License boundary: fresh MIT Julia code threading existing internal helpers; no `drmTMB` GPL source vendored.
