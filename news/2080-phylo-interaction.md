- **Fit host–partner effects with two phylogenies (#2080, #2100).**
  Use `phylo_interaction(1 | host:partner)` with `tree1` for hosts and
  `tree2` for partners in Gaussian, Poisson and negative binomial (NB2) models.
  Gaussian models also allow `sigma ~ z` or a pair slope such as
  `phylo_interaction(0 + x | host:partner)`. `fitted(fit)` includes pair
  effects and `predict(fit, newdata)` sets them to zero. Tests compare the
  Gaussian estimates with drmTMB even when missing rows remove a whole pair.
