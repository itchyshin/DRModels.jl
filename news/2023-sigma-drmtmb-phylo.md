- **`sigma(fit; rule=:drmtmb)` for the bivariate phylogenetic location-scale fit (refs #2023).**
  It returns `sigma1` and `sigma2` at the fitted species modes, as drmTMB's `sigma()` does.
  Only this ML fit without missing responses is covered; other fits are refused. The native
  `sigma(fit)` still returns the population scales.
