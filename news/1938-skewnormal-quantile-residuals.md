- **Quantile residuals for `SkewNormal()` fits (#1938).** `residuals(fit; type = :quantile)` now
  works for SkewNormal, using drmTMB's mapping from mean, SD and slant; before, it threw an
  `ArgumentError`. A mean random intercept `(1 | g)` is integrated out. SkewNormal fits with
  `sd(g) ~ …` are still refused.
