- **A zero-inflated or hurdle count fit with `(1 | g)` whose only fault is a zero-mass predictor at 15 or beyond reads `:boundary` (#1470).**
  The restart step for these fits (ZIP, ZINB, truncated and hurdle NB2 with a random
  intercept) treats a zero-inflation or hurdle linear predictor of 15 or more in absolute
  value in any row as a boundary and refits from interior starts. When no interior fit was
  found, the optimiser flag was cleared, so `convergence_status` read `:not_converged` even
  if the optimiser had finished, the covariance was finite and positive definite and the
  log-likelihood was reproduced from the estimates. Such a fit now keeps the optimiser flag
  and reads `:boundary`, provided the objective is stationary. `is_converged` stays `false`.
  The largest absolute predictor is stored in `fit.scales[:zi_eta_boundary]`. Fits with any
  other fault are unchanged, and so are estimates and log-likelihoods. drmTMB has no rule for
  this predictor.
