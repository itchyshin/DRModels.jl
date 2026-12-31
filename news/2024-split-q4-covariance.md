- **Standard errors and convergence status for split bivariate fits (refs #2024; changes reported
  uncertainty).** A two-response fit with one group covariance for the means and another for the
  scales (`phylo(1 | location | g)` on `mu1`, `mu2` and `phylo(1 | scale | g)` on `sigma1`,
  `sigma2`, or `relmat()`, `animal()`, `spatial()`) holds the covariance entries between the two
  blocks at 0. `vcov` treated those entries as estimated. It was then either missing, with the
  warning "Hessian is not positive definite at the optimum", or finite with standard errors for
  entries that were never estimated and wrong ones for the rest. `convergence_status` read
  `:not_converged` for good fits. `vcov`, `stderror`, `confint`, `coeftable`, `check_drm`,
  `bridge_diagnostics` and `convergence_status` now use the estimated entries only. `vcov` keeps its
  size; the rows, columns, standard errors and Wald limits of the entries held at 0 are `NaN`.
  `bias_correct` treats those entries as constants. Estimates and log-likelihoods do not change, and
  neither do fits with one full covariance. For these split fits the Hessian is now
  taken in units of each response, so the standard errors scale with the response; where it is not
  positive definite, where the fit did not converge, or where the optimiser stopped away from the
  maximum (the score predicts a gain of more than 0.05 log-likelihood units; seen for responses in
  very large or very small units, under ML and REML), no standard error is reported. `coeftable` and `show` now print `NaN`, as
  `stderror` does, at a flagged boundary coordinate of any fit.
