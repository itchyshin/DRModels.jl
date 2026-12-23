- **Separated ordinal fits no longer read as converged (#1221, #1435).** A fixed-effect
  `CumulativeLogit()` fit with (quasi-)complete separation has no finite maximum-likelihood
  estimate. It already warned; now `is_converged(fit)` and `check_drm(fit).ok` are `false`, with or
  without standard errors. `convergence_status(fit)` is `:degenerate`, or `:not_converged` when the
  optimiser did not finish or the Hessian at the stopping point is not finite. Data that used to
  stop with an error about the Hessian now return a fit: see the #1220, #1221 entry on fits returned
  on separated data. Estimates and finite standard errors are left as fitted. Rows with zero weight
  are ignored by the separation check.
