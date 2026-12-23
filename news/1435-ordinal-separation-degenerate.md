- **Separated ordinal fits report `:degenerate` (#1221, #1435).** A fixed-effect `CumulativeLogit()`
  fit with (quasi-)complete separation has no finite maximum-likelihood estimate. It already warned;
  now `convergence_status(fit)` is `:degenerate`, or `:not_converged` when the optimiser did not
  finish or the Hessian at the stopping point is not finite, and `is_converged(fit)` and
  `check_drm(fit).ok` are `false`, with or without standard errors. Estimates and standard errors are left as fitted. Rows with
  zero weight are ignored by the separation check.
