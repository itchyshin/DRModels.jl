- **Separated Beta-binomial fits report `:degenerate` (#1220, #1435).** A fixed-effect `BetaBinomial()`
  fit with (quasi-)complete separation has no finite maximum-likelihood estimate. Such a fit
  now warns, `convergence_status(fit)` is `:degenerate`, and
  `is_converged(fit)` and `check_drm(fit).ok` are `false`. Estimates are left as fitted. Rows with zero
  weight are ignored by the separation check. With standard errors, perfectly separated data no longer
  stop with an error: see the #1220, #1221 entry on fits returned on separated data.
