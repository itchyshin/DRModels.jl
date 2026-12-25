- **`convergence_status` asks how far the optimiser still has to go, in standard errors (refs #1798,
  #1432).** A fit is `:not_converged` when one more Newton step would move any parameter by more than
  0.001 of its standard error, the rule drmTMB uses. The old rule, a gradient relative to the size of
  the parameters and the log-likelihood, changed with the units of the data and with the number of
  observations. Some fits change status; estimates and standard errors do not. The new
  `convergence_info(fit)` returns the status with that distance, the parameters at a boundary, and the
  optimiser's result, under drmTMB's names. A parameter without a standard error is still judged by
  the old rule. The default stopping rules of the q=4 ML fits are tightened with it (next entry).
