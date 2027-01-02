- **`associate_pairs()` adds positional signature parity, `PairAssociation` accessors, and explicit drmTMB refusals (#2138).**
  `associate_pairs(fit_1, fit_2, kernel, association = nothing; marginal = :LA)` now
  accepts `kernel` and `association` positionally alongside keywords. `PairAssociation`
  now implements `nobs`, `loglik`, `loglikelihood`, `coef`, `coefnames`, and `fitted`
  (returning the two frozen marginal fitted vectors as an `n x 2` matrix in margin
  order), and explicitly refuses `update`, `rho12`, `corpairs`, `residuals`, and
  `sigma` with `ArgumentError`, matching `drmTMB`.
