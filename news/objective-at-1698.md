- **`objective_at(fit, at)` evaluates the unpenalized negative log-likelihood (#1698).**
  Labels are `fixef:<parameter>:<coef>`, the same public names as drmTMB.
  Omitted labels keep the fitted value. At the fitted point the value equals
  `-loglik(fit)`. The fit is not changed.
