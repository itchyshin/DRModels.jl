- **Gradients and profile curves of location-scale fits with linked random effects use the right
  parameter order (#1660, #1670).** For `(1 | p | g)` in both `mu` and `sigma`, `gradient`, `hessian`,
  `parameter_surface`, `profile_curve` and the convergence checks evaluated the likelihood with the last
  two covariance values exchanged. `profile_curve` could stop with `below_reference`. The estimates,
  standard errors and log-likelihood were right and do not change; the reported gradient, Hessian and
  convergence status can. With `se = false`, such a fit away from a boundary was reported as
  `:degenerate`; it now gets the same status as with standard errors. `fit.nll` itself still takes the
  values in its own order; see `?gradient`.
