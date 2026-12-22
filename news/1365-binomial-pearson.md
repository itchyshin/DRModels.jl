- **Pearson residuals for fixed-effect Binomial fits (refs #1365).**
  `residuals(fit; type = :pearson)` now works for `Binomial()`, on the proportion
  scale `(s / n - p) / sqrt(p (1 - p) / n)`. A `cbind(successes, failures)` fit with
  varying trials matches drmTMB 0.8.1 to 1e-6. Fits with random effects are
  refused by name. That now includes a correlated `(1 + x | g)` or a coupled
  `(1 | p | g)` block, which used to return a residual that ignored the block for
  Poisson, NegBinomial2, Gamma and Beta fits.
