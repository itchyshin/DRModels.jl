- **`BetaBinomial()` and `CumulativeLogit()` return a fit on separated data instead of stopping with an error (#1220, #1221).**
  On (quasi-)completely separated data the Hessian at the stopping point can hold `Inf` or
  `NaN`. The two fixed-effect fitters then stopped with `ArgumentError: The Hessian ...
  contains Inf or NaN entries`, so there was no fit to inspect. `BetaBinomial()` did this on
  separated `cbind` data, and `CumulativeLogit()` on some completely separated data (five
  ordered levels separated by one predictor in 80 rows, for example). Both now
  return the fit as `Binomial()` does: the covariance is `NaN`, the Wald standard errors
  are not finite, `is_converged` is `false`, and a warning says the Hessian is not finite.
  The separation warning is unchanged. Fits with a finite Hessian are unchanged.
  The status of such a `CumulativeLogit()` fit is `:not_converged` or `:degenerate`.
  Both fitters also stopped on some separated data with `AssertionError: isfinite(phi_c) &&
  isfinite(dphi_c)` from the line search of the optimiser, with or without standard errors
  (a predictor in units of 100, or one far from zero, for example). That fit is now rerun with a
  backtracking line search and returned. This holds for the default optimiser: with
  `DRMControl(optimizer = :bfgs)` a few separated `CumulativeLogit()` fits still stop with
  "none of the 1 starts reached a finite objective", as before. Bootstrap refits: a separated `BetaBinomial()` or `CumulativeLogit()`
  refit used to stop with the Hessian error and so was counted as failed. Now that it is
  returned, `bootstrap_result`, `bootstrap_summary` and `bootstrap_ci` with the default
  `check_converged = true` drop it as they drop a separated `Binomial()` refit (#1570), so it
  is still counted in `failed`. Separated refits with a finite Hessian were counted as good
  before; they are now dropped too. The bootstrap warning about a separated original fit, given
  only for `Binomial()` until now, is also given for these two families.
