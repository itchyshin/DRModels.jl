- `phylo_interaction(1 | host:partner)` now fits a pair effect on the mean
  for Gaussian, Poisson and negative binomial (NB2) responses. Supply
  `tree1` for the host and `tree2` for the partner. Gaussian models can
  also use `sigma ~ z` or a pair slope such as
  `phylo_interaction(0 + x | host:partner)`. `fitted(fit)` includes the
  fitted pair effects. `predict(fit, newdata)` sets them to zero. (#2080)
