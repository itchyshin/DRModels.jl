- **New experimental function `objective_at(fit, at)`: the unpenalized negative log-likelihood at coefficients you choose (#1698).**
  Labels are `fixef:<parameter>:<coef>`, the same public names as drmTMB.
  Omitted labels keep the fitted value. At the fitted point the value equals
  `-loglik(fit)`. A fit that does not store that objective is refused with an
  error, for example a Gaussian REML fit with crossed random effects. A REML
  fit does not accept labels of the mean, as in drmTMB. drmTMB's
  `sd:` and `cor:` labels are not supported yet. The fit is not changed.
