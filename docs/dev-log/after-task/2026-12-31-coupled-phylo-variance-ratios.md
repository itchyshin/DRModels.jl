# After-task: variance ratios on Gaussian phylogenetic location-scale fits (2026-12-31)

## What changed

- `src/heritability.jl`: `heritability`, `repeatability` and `icc` now accept the
  Gaussian location-scale phylo route (`y ~ x + phylo(1 | g)`, `sigma ~ phylo(1 | g)`).
  `_glsp_ratio_layout` reads the coupled block (`:recov` = [log L11, log L22, L21],
  `phylo_coupled = true`) and the separate block (`:resd_mu`, `:resd_sigma`).
  The ratio is drmTMB's `σ_a² / (σ_a² + exp(2 b₀ + 2 ω²))`, with `σ_a² = Λ11` and
  `ω² = Λ22 = L21² + L22²`. `_vc_logvar` gained two inputs: `omega_raw` (raw Cholesky
  loadings that add `θ²` to `ω²`) and `logc` (the log tip variance). Every other route
  passes `Int[]` and `0.0`, so its numbers do not change. The profile method inverts
  the `logc` shift when it sets the focal coordinate. `phylo(1 | g)` on `sigma` only,
  and a `sigma` formula with fixed covariates, are refused with specific messages.
- Correlation bound (second pass, after the Kohaku run: 22 passes, 17 failures). The
  reference fit's ML optimum has `|cor(mu, sigma)| = 0.999999`, drmTMB's bound, where
  the route reports `vcov` as all `NaN`, so the delta SE was `Inf` and the CI `NaN`.
  drmTMB's SE there is the `(beta, log sd)` block of its `sdreport` inverse, which
  equals the inverse Hessian with the correlation held fixed (derivation in
  `NOTES-decision.md` and above `_glsp_coupled_edge_vcov`).
  - `src/gaussian_locscale_phylo.jl`: on a coupled ML fit that wins on the bound, the
    route inverts the central-difference Hessian of the bound objective
    (`_glsp_coupled_edge_vcov`; the Hessian code is factored out of `_glsp_fd_newton`
    into `_glsp_fd_hessian`, same arithmetic), maps it to the public order and stores it
    as `scales[:phylo_vcov_cor_fixed]`. `_glsp_unscale_fit` gives it the same Jacobian
    as `vcov`. `_glsp_coupled_ml_edge` also returns its objective.
  - `src/heritability.jl`: `_glsp_bound_ratio_vcov` hands that covariance to the delta
    method when the fit is coupled and its `vcov` has no finite entry.
    `_refuse_glsp_profile` (was `_refuse_glsp_reml_profile`) also refuses
    `method = :profile` on a coupled fit on the bound.
  - `src/gaussian_core.jl`: `:phylo_tree_height` and `:phylo_vcov_cor_fixed` are
    bookkeeping keys (never in `sigma()`, the bridge dpars or `simulate(newdata)`).
- Unchanged by design: estimates, log-likelihood, `vcov`, `stderror`, `confint` and
  `convergence_status` of every fit, including this one (`:boundary`; drmTMB says
  "converged"; recorded in `NOTES-decision.md`).

## Evidence

Nothing has been run on the authoring machine (no Julia/R, by instruction). The first
pass ran on Kohaku (Julia 1.10.12): estimate 0.35858 matched drmTMB, the SE did not.
`test/test_coupled_phylo_heritability.jl` now asserts, on the drmTMB 0.9.0 fixture:
logLik −186.455652500812; h² = R = ICC = 0.3586, SE 0.1235, CI [0.1166, 0.6006]
(tolerance 1e-3), `status === :ok`; that the fit is on the bound, `convergence_status`
is `:boundary` and `vcov` is all `NaN`; that the bound-fixed covariance is finite,
symmetric, positive semi-definite and has the expected null vector; the profile
refusal. Hand-built checks: the covariance helper on a quadratic objective (exact
`J A⁻¹ Jᵀ`), the delta SE equals the one in drmTMB's coordinates, the unscale
Jacobian, and fall-backs (no stored covariance, finite `vcov` wins, wrong size).

## Rose check

The claims are limited to what the tests assert. Status stays **pending** until the
Totoro/Kohaku run (see `check-log.d/2026-12-31-coupled-phylo-variance-ratios.md`).
The SE match rests on the `O(sech² eta)` argument; if drmTMB's `eta` were moderate the
two could differ in the third decimal, which the 1e-3 test would show. On
non-ultrametric trees, the tip scale used is the tree height, the height-1 convention
this route already fits on.
