- **A collapsed random-intercept SD in the zero-inflated, hurdle and zero-truncated count routes is now `:boundary`, not `:not_converged` (#2060).**
  This covers `TruncatedNegBinomial2()` with `(1 | g)` and the `zi` / `hu` fits with `(1 | g)`
  that share its restart step. When the group SD went to zero and nothing else was wrong, that
  step cleared the optimiser flag. `fit.converged` is now `true` for such a fit,
  `convergence_status` is `:boundary`, and `is_converged` stays `false`. Estimates and
  log-likelihoods are unchanged. `loglik`, `aic`, `bic`, `aicc` and `deviance` therefore no
  longer warn about such a fit. These routes also warn only for the fit they return: the
  singular-Hessian warning appeared once for every internal restart, and the "lower search
  bound" warning could come from a discarded restart. A fit that ends at the log-SD search
  bound keeps its previous status.
