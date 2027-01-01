- **Information-criterion accessors take the convergence rule (refs #2040).** `loglik`,
  `loglikelihood`, `aic`, `bic`, `aicc` and `deviance` accept `rule = :native` (default) or
  `:drmtmb`, and `convergence_status(fit; rule = :drmtmb)` is now available. For q=4 structured
  bivariate ML fits the `:drmtmb` rule uses the engine diagnostic with pinned coordinates left
  out, so a fit it calls converged no longer warns `not_converged`. REML fits and all other
  routes give the same verdict under both rules. Estimates, log-likelihoods and default
  behaviour do not change.
