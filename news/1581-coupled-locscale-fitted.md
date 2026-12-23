- **`fitted()` and `residuals()` work by default on coupled location-scale fits
  (refs #1581).** A fit with `(1 | p | g)` on both the mean and `sigma` now keeps its
  fitted random-effect modes, so the default `re = :conditional` returns the
  conditional mean instead of an error that asked for `re = :zero`. This covers both
  families on this route, NegBinomial2 and Gamma. Estimates and log-likelihoods do
  not change.
