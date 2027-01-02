- **Eleven more routes set `converged` by the unit-free rule, not the absolute `1e-8` gradient (#1050).**
  `fit.converged` was `Optim.converged && Optim.g_converged` on these routes, and
  `Optim.g_converged` is the absolute test `|g| <= 1e-8`. A predictor in large units
  moves the gradient with it, so the same stationary fit read `converged = false`
  (`x * 1e5` to `x * 1e7` in the new test, with the log-likelihood of the unscaled fit).
  The flag is now the one the other routes use: the optimiser was not stopped by its
  iteration limit, and the Newton step is at most `1e-3` standard errors in every
  coordinate. Routes: `SkewNormal()` fixed effects and `sd(g) ~ z`; `TruncatedPoisson()`
  fixed effects and `sd(g) ~ z`; `ZeroOneBeta()` fixed effects, `(1 | g)` and `sd(g) ~ z`;
  Gaussian `meta_V()` fixed effects and with `(1 | g)`; the bivariate `Student()` fit;
  and `fit_phylo_interaction`. Estimates, log-likelihoods and covariances do not change.
  A fit stopped at its start by a loose `g_tol` now reads not converged on these routes.
  With `se = false` the Hessian is still computed for this check, unless the fit hit the
  iteration limit. Not covered by this entry, and not yet moved
  when it was written: the flag of the sparse Gaussian location-scale fits
  (`gaussian_sparse_lss.jl`, two places), the `sigma` random-effect Laplace fits
  (`gaussian_locscale_phylo.jl`, and the internal fitters in `locscale_sigma.jl` and
  `locscale_corr.jl`, which `drm()` does not reach), the mixed-family pair fit
  (`mixed_family.jl`), the three joint missing-data fitters (`joint_missing_finite.jl`,
  `joint_missing_two_predictor.jl`, `joint_missing_predictor.jl`),
  `gaussian_rs_sigma_ranef.jl` (which accepted the absolute rule or a looser gradient
  bound that still depended on predictor units), and the places where the rule only
  decides whether a restart is run. A later move of any of these has its own entry.
  Issue #1050 was left open for them. One false alarm is known: a `Gamma()` fit with
  `sigma ~ 1 + (1 | g)` read `:converged` at `x` and `:not_converged` at `x * 1e6`, with the same
  log-likelihood. That fit goes through `sigma_ranef_blocks_laplace.jl`, which has a unit-free
  test of its own after the absolute one; the false alarm there is not yet explained.
