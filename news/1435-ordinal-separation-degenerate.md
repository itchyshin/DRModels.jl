- **Separated ordinal fits no longer read as converged (#1221, #1435).** A fixed-effect
  `CumulativeLogit()` fit with (quasi-)complete separation has no finite maximum-likelihood
  estimate. It already warned; now `is_converged(fit)` and `check_drm(fit).ok` are `false`, with or
  without standard errors. `convergence_status(fit)` is `:degenerate` or `:not_converged`, depending
  on where the optimiser stopped: of eight test calls on separated data four read `:degenerate` and
  three `:not_converged`. The eighth, three categories in the exact order of `x` with `se = true`,
  stopped with an error that says the Hessian contains Inf or NaN entries; the same data with
  `se = false` gave a fit that reads `:not_converged`. Estimates and standard errors of a fit that
  is returned are left as fitted. Rows with zero weight are ignored by the separation check.
