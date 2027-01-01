- **`SkewNormal()` with random effects on the mean depends much less on the units of `y`
  (refs #2049).**
  The random-effect log SD started at an absolute `log(0.3)`. On a small response the first
  optimiser step could run to the lower search bound (31.26 log-likelihood units below the
  maximum in the reported case, `y * 1e-4`); at `y * 1e6` the fit could stop at its start and
  read `:boundary`. The fit is now also started at 0.3 times the residual SD, and that result is kept when it
  has the higher log-likelihood; otherwise the result is the one from before. These fits take about
  twice as long.
