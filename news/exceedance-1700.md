- **`exceedance(fit, threshold)` for a univariate Gaussian (#1700).**
  Returns `Pr(Y > threshold)` at the population mean and standard deviation.
  `lower_tail=true` returns `Pr(Y ≤ threshold)`. `calibrated` is `false`.
  Bivariate and non-Gaussian fits are refused, as are fits with a random or
  structured term or `meta_V`.
