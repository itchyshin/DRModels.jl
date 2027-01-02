# Coupled location-scale `fit.nll` accepts public `fit.theta` (refs #1660)

## What changed

Issue #1660 option A. `_fit_locscale_frontend` stores `_LocScalePublicNLL` on the `DrmFit`. Calling that object evaluates the engine at `θ[perm]`. It does not pin the value at the fitted vector to the stored log-likelihood (see the 31 December note below). `LocScaleObjective` and direct `_fit_locscale` callers stay in engine order `[βμ; βψ; log L11, L21, log L22]`.

Callers that need the engine unwrap it with `_locscale_engine` and keep their existing permutation: `_ls_profile_result`, `_fit_objective_gradient`, `_check_max_abs_grad`, `objective_at`, bootstrap preparation, Gamma shape detection, and the bridge formula renderer. `_public_order_objective` returns the stored public objective unchanged, so those paths do not permute twice.

`bridge_diagnostics(fit).route` is the stored type name, so a coupled location-scale fit now reports `"_LocScalePublicNLL"`.

PR #1670 fixed the public gradient and Hessian and left `fit.nll(fit.theta)` in engine order.

## Verification

Baseline on `ba1fceb85`, Julia 1.13.4, seed 20260831, Gamma coupled fit, `se=false`:

- `fit.theta` bits `4603913115198673486,4597962653622118095,4609322597089891837,13833539654295310891,13845622782009788660,13814959741503099490`
- `loglik` `-41.24361359764232`
- `fit.nll(fit.theta)` `53.389910322028285`
- engine-order nll `41.243613597642316`
- `maximum(abs, gradient(fit))` `5.280268122001485e-9`
- `convergence_status` `:boundary`
- `check_drm` grad source `:locscale`

After the change, the same fixture kept the theta bits, the log-likelihood, the gradient, the status, and the grad source. `fit.nll(fit.theta)` became `41.24361359764232` (that run pinned the value; the unpinned call returns the engine's value, equal to `-loglik` up to rounding). The raw engine at public theta stayed `53.389910322028285`.

Touched tests on Julia 1.13.4 with BLAS threads 1 all passed: public-order 14+16, `objective_at` 19+26, profile status 111, raw-K 28+3, simulate helpers 191, bootstrap simulator 100, bootstrap refit 15, profile threads 38+29, public phylo 13, bridge tree 21, simulate draw 6, quantile coverage 24, frontend 10+1, quantile residuals 47. No `convergence_status` expectation was edited. The issue fixture stayed `:boundary`. The second public-order fixture stayed `:converged`. The bridge-tree fixture stayed `:boundary`.

## 31 December: the pin removed

Review found that pinning the value at `fit.theta` made `hessian(fit)` wrong on coupled fits: the finite-difference Hessian evaluates that point on its diagonal, and the offset of about 1e-11 between the stored and the computed value became errors of order 1. `_locscale_public_nll` now stores the unpinned wrapper. A test in `test_locscale_public_theta_order.jl` compares standard errors from `inv(hessian(fit))` with `vcov(fit)` (relative error below 1e-3; it was 0.024 with the pin).

## Rose audit

Claim: public `fit.nll` matches `-loglik` at `fit.theta`, and estimates are bitwise unchanged on the issue fixture. Evidence: the repro above. Scope: coupled Gamma and NB2 `drm()` fits that go through `_fit_locscale_frontend`. Direct `LocScaleObjective` construction is unchanged. No drmTMB source is vendored.
