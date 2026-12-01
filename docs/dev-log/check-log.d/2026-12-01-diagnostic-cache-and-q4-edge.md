# Diagnostic cache isolation and q4 boundary test

## Source and environment

The candidate is based on current `main` commit `3459a09c0a9cded56be3b4258b9c2751a8c833ef`. Checks ran on macOS arm64 with Julia 1.13.4, one Julia thread, one OpenBLAS thread, and bounds checking enabled. The working candidate is isolated on `codex/fix-diagnostic-cache-current-main-20261201`.

## Checks

Command:

```sh
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --project --check-bounds=yes -e 'using Test; include("test/test_diagnostic_gradient_state.jl"); include("test/test_q4_reml_objective_convergence.jl")'
```

Result: exit 0. `test_diagnostic_gradient_state.jl` passed 50/50 assertions, including the formerly failing cache-preservation and repeatability checks. `test_q4_reml_objective_convergence.jl` passed 20/20 assertions, including the formerly failing feasible-tangent check.

The cache test originally failed under CI's bounds-checking mode because convergence diagnostics called the live AGHQ diagnostic cache. The candidate evaluates those diagnostics from a copied cache snapshot. The q4 test used optimizer-internal covariance order while perturbing public fit parameters; the candidate now constructs the tangent and finite-difference perturbations in public `:recov` order.

These are focused checks on the candidate, not full `Pkg.test()` or hosted CI. Full current-head package checks and docs/site workflows remain required before acceptance. The independent gllvmTMB docs-only fix is tracked separately in PR #2054.
