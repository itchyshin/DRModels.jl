- **Gaussian REML fits with the fixed effects integrated out report their convergence (#2166).**
  The fits with `(1 | p | g)` in both `mu` and `sigma`, and those with a structured `sigma`
  intercept and `sd(g, level, sigma)`, read `:not_converged` in every case, so `coeftable` showed
  `NaN` standard errors. `convergence_status` now reads the restricted criterion they were fitted
  with. Estimates, log-likelihoods and `vcov` do not change. `objective_at` now also works for the
  structured `sigma` fit.
