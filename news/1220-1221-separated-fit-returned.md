- **`BetaBinomial()` and `CumulativeLogit()` return a fit on separated data instead of stopping with an error (#1220, #1221).**
  On (quasi-)completely separated data the Hessian at the stopping point can hold `Inf` or
  `NaN`. The two fixed-effect fitters then stopped with `ArgumentError: The Hessian ...
  contains Inf or NaN entries`, so there was no fit to inspect. `BetaBinomial()` did this on
  separated `cbind` data, and `CumulativeLogit()` on some completely separated data (five
  ordered levels separated by one predictor in 80 rows, for example). Both now
  return the fit as `Binomial()` does: the covariance is `NaN`, the Wald standard errors
  are not finite, `is_converged` is `false`, and a warning says the Hessian is not finite.
  The separation warning is unchanged. Fits with a finite Hessian are unchanged.
