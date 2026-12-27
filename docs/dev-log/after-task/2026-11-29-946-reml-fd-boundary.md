# 2026-11-29 — q=2 REML finite-difference zero-fill status (refs #946)

Shannon. Fisher on the status rule, Noether on the restricted-likelihood gradient. No subagents.

## What changed

`fit_coevolution_q2_reml` still stores a 0 when a central-difference probe is non-finite, so the line search keeps a finite gradient. The returned `status` is `:boundary` when that happens at the reported point. `converged` stays `Optim.converged`. The bivariate q=2 REML front end records `scales[:reml_fd_zero_fill]`, and `convergence_status` returns `:boundary` for that key. The key is bookkeeping, so it is not a dispersion parameter.

## Evidence

- `test/test_946_reml_fd_boundary.jl`: 13 passed. A non-finite probe gives `:boundary` even when the optimiser flag is true. A finite probe does not. A constructed fit with the scale key is `:boundary` and `is_converged` is false; the same fit without the key is `:converged`.
- `test/test_reml_q2_structured.jl`: 115 passed, including the `drm(...; method = :REML)` phylo front end.

## Rose

The claim is only the status. No speed, parity, or tolerance change. No drmTMB source. `fit.converged` is not rewritten.
