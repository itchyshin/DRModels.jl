- **NB2 slope and `sd(...)` routes warn at the dispersion limits (#959).** Correlated or independent slopes,
  and `sd(...)` formulas on the mean (these also with `hu`), now say when log sigma ran to the Poisson limit or past the
  upper guard in the likelihood. Estimates and convergence flags are unchanged.
