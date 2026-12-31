- `simulate(fit)` and `residuals(fit; type = :quantile)` now accept
  `rule = :drmtmb` and `seed = 42` on supported univariate fits.
  With two replicates, residuals use seeds 42 and 43. Simulations
  continue the same stream from seed 42. Native calls still use `rng`.
