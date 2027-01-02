- **`vc()` reads the correlation of `(1 + x | g)` fits with constant `sd()` formulas on the right scale (refs #2102).**
  With `sd(g, coef(intercept)) ~ 1` and `sd(g, coef(x)) ~ 1`, or one of them, Poisson and
  NegBinomial2 fits store the correlation as `g:atanh_rho`, but `vc()` read it as a Cholesky
  parameter. The variances were right and the covariance was wrong (0.060431 instead of 0.061638
  in the Poisson example of the issue). It now matches drmTMB and the same model without the
  formulas. Binomial blocks of two or more coefficients had the same fault and are also corrected.
  Estimates and log-likelihoods do not change.
- **Binomial `(1 + x | g)` with an `sd()` formula on one coefficient fits again (refs #2102).**
  `drm()` stopped with an `InexactError`. `vc()` and `re_sd()` refuse this fit with an
  `ArgumentError`.
- **`vc()` and `re_sd()` report constant SDs of independent terms (refs #2102).** For
  `(1 | g) + (0 + x | g)` with intercept-only `sd()` formulas they refused with "models the
  random-effect SD with covariates". They now return the same names (`:g` and `Symbol("g:x")`,
  Gaussian fits included) and values as the model without the formulas, and `coef(fit, :sd)` returns the log SDs for NegBinomial2 too. Because the
  SDs are now readable, `convergence_status` checks them against its small-SD boundary, as it does
  for the model without the formulas. An `sd()` formula with a covariate is still refused.
