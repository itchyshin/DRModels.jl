- **Gaussian fits with structured or several random effects report `converged` from a unit-free check (#1462, #1050).**
  Fits with `relmat`, `phylo`, `animal` or `spatial` terms, with `(1 + x | g)`,
  with two or more random intercepts, or with a random effect on `sigma` could
  read `converged = false` only because a predictor was in large units. The flag
  now needs a Newton step that is negligible in standard-error units. Estimates
  do not change.
- **Structured Gaussian fits with `sigma ~ x` no longer stop with a line-search `AssertionError` (#1462).**
  A predictor in large units could trigger it, and a bootstrap then dropped that
  refit. The fit is now tried again with a safer line search. Fits that worked
  before are unchanged.
