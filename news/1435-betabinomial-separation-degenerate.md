- **Separated Beta-binomial fits report `:degenerate` (#1220, #1435).** A fixed-effect `BetaBinomial()`
  fit with (quasi-)complete separation has no finite maximum-likelihood estimate. When such a fit is
  returned, for example with `se = false`, it now warns, `convergence_status(fit)` is `:degenerate`, and
  `is_converged(fit)` and `check_drm(fit).ok` are `false`. Estimates are left as fitted. Rows with zero
  weight are ignored by the separation check. With standard errors, perfectly separated data still stop
  with the error that names separation.
