- **Fixed-effect `Beta()` fits report `converged` from a unit-free check (#1225, #1050).**
  A location-scale fit that stalled far from a stationary point (for example
  `sigma ~ site` on the barley data) reported `converged = true`. The flag now
  needs a Newton step that is negligible in standard-error units, as in the
  Gaussian and Student routes. Estimates and standard errors do not change.
