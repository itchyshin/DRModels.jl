- **Sparse Gaussian location-scale fits judge convergence without units (refs #1050).** The
  structured-scale routes (one and several components, ML and REML) now report `converged` from
  the score scaled by the Hessian, and only when the optimiser was not stopped by its iteration
  limit and the Hessian could be evaluated. Estimates and log-likelihoods do not change. The
  `converged` flag of some fits can differ from before.
  On the one-component REML route, a finite-difference step at which the restricted likelihood
  cannot be factorised now gives `NaN` standard errors, not ones computed from a penalty value.
