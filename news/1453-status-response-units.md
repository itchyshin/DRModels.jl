- **`convergence_status` no longer changes with the units of the response (refs #1453).**
  For `Gaussian`, `Student`, `SkewNormal` and their bivariate fits, random-effect
  SDs and standard errors of the location (`mu`, `mu1`, `mu2`) are now divided by
  `sd(y)` before the `1e-4` boundary cut and the inflated-SE rule, as drmTMB does.
  Before, the same data times `1e-4` could read `:boundary` and times `1e4`
  `:degenerate`. Other families and terms are unchanged.
