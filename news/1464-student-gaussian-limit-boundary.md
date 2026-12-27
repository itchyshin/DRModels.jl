- **A `Student()` fit at the Gaussian limit is `:boundary`, not `:converged` (#1464, #969).**
  When the data have no heavy tails, `ν` runs off and its standard error is not
  valid. A fit with a fitted `ν` above 1000 in every row now has
  `convergence_status(fit) === :boundary`, so `is_converged(fit)` is `false`.
  Estimates, standard errors and the log-likelihood do not change.
