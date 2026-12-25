- **Standard errors from exact gradients on two more routes (refs #1091; changes some standard
  errors and statuses).** Ordinary `(1 | g)` fits with `marginal = :Laplace` (Poisson, Binomial,
  NegBinomial2, Gamma, Beta), and Gaussian `phylo(1 | species)` fits with `method = :REML`, took
  their standard errors from second differences of the likelihood, which carry its evaluation error.
  They now use the exact gradient, so reported standard errors can move in the later digits. The REML
  fit is also optimised with its exact gradient, and estimates can move by about the stopping
  tolerance.
  More can change for REML fits whose residual or phylogenetic SD runs to zero: the log of that SD can
  move further towards zero, its standard error can become `NaN`, and the fit can read `:degenerate`
  where it read `:converged`. In 96 simulated REML fits the status changed in this way in 6 (Julia
  1.10) or 7 (Julia 1.13), all with one row per species and a residual SD near zero; their
  log-likelihoods rose by less than 1e-5. In 84 or 83 fits the status stayed the same and no standard
  error moved by more than 0.1%. On `ape::carnivora` the standard errors now agree with drmTMB's to
  about 1e-5 (relative); the two SDs' were 0.2% and 0.4% off.
