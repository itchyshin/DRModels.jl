- **New manual page on quantile residuals (refs #1101).** It explains that
  `residuals(fit; type = :quantile)` is marginal by default (a random intercept is
  integrated out) while drmTMB's quantile residuals are conditional on the fitted
  modes, and that `quantile_reference = :plugin` gives the drmTMB convention. No
  numbers change.
