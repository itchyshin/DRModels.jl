- **`Student()`, `Tweedie()`, `CumulativeLogit()`, `LogNormal()`, temporal and `marginal = :VA` fits report `converged` from a unit-free check (#1460, #1050).**
  A good fit could read `converged = false` only because a predictor was in
  large units, and a bootstrap then dropped good refits. The flag now needs a
  Newton step that is negligible in standard-error units. Estimates and standard
  errors do not change. A fixed-effect fit with `se = false` that did not hit its
  iteration limit now computes one Hessian for the flag.
