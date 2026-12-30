- **Pearson residuals for all fixed-effect families that drmTMB covers (#1365).**
  `residuals(fit; type = :pearson)` now also works for `Student()`, `SkewNormal()`,
  `Tweedie()`, `ZeroOneBeta()`, `BetaBinomial()`, `CumulativeLogit()` and
  `TruncatedNegBinomial2()`, and for zero-inflated (`zi`) and hurdle (`hu`) counts. The
  values match drmTMB 0.9.0 to 1e-6 on one fixture per family. `Student()` divides by the
  t scale, not the SD, as drmTMB does. `TruncatedPoisson()`, bivariate fits and random
  effects are still refused. drmTMB also returns Pearson residuals for a univariate Gaussian
  model with a dense known sampling covariance; `drm` does not fit that model. `re` and `quantile_reference` other than their defaults are
  now refused with `type = :pearson`; before, they were ignored.
  A Gaussian fit with `phylo()` in the `sigma` formula is now
  refused too. It used to return residuals that ignored that random effect, so they did not
  match drmTMB's.
