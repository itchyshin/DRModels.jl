- To **reproduce seeded drmTMB draws** on supported univariate fits (#2138),
  pass `rule = :drmtmb, seed = 42, nsim = 2` to `simulate(fit)` or
  `residuals(fit; type = :quantile)`. Simulations use one stream from seed 42.
  Discrete quantile residuals use seeds 42 and 43. Continuous quantile
  residuals repeat across columns. Native calls still use `rng`.
