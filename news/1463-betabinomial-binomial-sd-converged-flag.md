- **`BetaBinomial()` fits and `Binomial()` fits with a group SD formula report `converged` from a unit-free check (#1463, #1050).**
  A good fit could read `converged = false` only because a predictor was in
  large units. The flag now needs a Newton step that is negligible in
  standard-error units, and a fit stopped by its iteration limit is still
  unconverged. `Binomial()` fits with independent group terms and SD formulas
  use the same rule when they compare restarts, so in rare cases a different
  restart is kept.
