- **`Poisson()` and `Binomial()` fits report `converged` from a unit-free check (#1459, #1050).**
  A good fit could read `converged = false` only because a predictor was in
  large units. The flag now needs a Newton step that is negligible in
  standard-error units, as in the Gaussian and `Beta()` routes. Some fits move
  from `:not_converged` to `:converged`, or to `:boundary` when the group SD is
  near zero. Estimates and standard errors do not change. A fit with
  `se = false` that did not hit its iteration limit now computes one Hessian
  for the flag, which adds a little time to each bootstrap refit.
