- **`fitted_distribution(fit)` for a univariate Gaussian (#1699).**
  Returns the population mean and standard deviation on the response scale,
  with vectorised `d`, `p`, and `q`. Matches drmTMB's field list for this
  family. Bivariate and non-Gaussian fits are refused, as are
  fits with a random or structured term or `meta_V`.
