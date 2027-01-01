- **A `sigma ~ phylo(1 | g)` SD at zero is `:boundary` (#2168).** It read `:degenerate` with every standard
  error `NaN`. The status now matches drmTMB and the fixed effects keep their standard errors; the SD's row
  of `vcov` stays `NaN`. `is_converged` is still `false`, and estimates are unchanged.
