- **Standard errors from exact gradients on two more routes (refs #1091).** Ordinary
  `(1 | g)` fits with `marginal = :Laplace` (Poisson, Binomial, NegBinomial2, Gamma, Beta), and
  Gaussian `phylo(1 | species)` fits with `method = :REML`, took their standard errors from second
  differences of the likelihood, which carry its evaluation error. They now use the exact gradient,
  so reported standard errors can move in the later digits. The REML fit is also optimised with its
  exact gradient, and estimates can move by about the stopping tolerance.
