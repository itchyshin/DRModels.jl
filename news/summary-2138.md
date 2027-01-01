- **Ask for the full model summary with `summary(fit; report = :drmtmb)` (Refs #2138).**
  The report separates coefficient estimates from response-scale parameters,
  random-effect covariances and variance shares. It also reports the likelihood
  and convergence diagnostics. `summary(fit)` still returns the coefficient table.
