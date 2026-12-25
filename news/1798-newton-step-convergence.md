- **`convergence_status` asks how far the optimiser still has to go, in standard errors (refs #1798,
  #1432).** A fit is `:not_converged` when one more Newton step would move any parameter by more than
  0.001 of its standard error, the rule drmTMB uses. The old rule, a gradient relative to the size of
  the parameters and the log-likelihood, changed with the units of the data and with the number of
  observations. Some fits change status; estimates and standard errors do not. The new
  `convergence_info(fit)` returns the status with that distance, the parameters at a boundary, and the
  optimiser's result, under drmTMB's names. A parameter without a standard error is still judged by
  the old rule. A q=4 phylogenetic ML fit that stopped on its default tolerances now often reads
  `:not_converged`; refit with `q4_g_tol = 1e-5, q4_f_reltol = 1e-12`.
