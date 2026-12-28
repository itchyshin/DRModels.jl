- **`SkewNormal()` with one `(1 | g)` no longer depends on the units of `y` (refs #2049).**
  The random-effect log SD started at an absolute `log(0.3)`. On a small response the first
  optimiser step could run to the lower search bound (31.26 log-likelihood units below the
  maximum in the reported case, `y * 1e-4`); at `y * 1e6` the fit could stop at its start and
  read `:boundary`. The start is now 0.3 times the residual SD.
