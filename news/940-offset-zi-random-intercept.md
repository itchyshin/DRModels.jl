- **`offset(...)` now works with `zi` and `(1 | g)` (refs #940).** `Poisson()` and
  `NegBinomial2()` accept a mean offset (coefficient fixed at 1) together with a
  zero-inflation part and one random intercept, as drmTMB does. It is checked against
  drmTMB 0.8.1 on one simulated data set per family. Hurdle, truncated and skew-normal
  models with `(1 | g)` still refuse an offset.
