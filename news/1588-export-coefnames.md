- **`coefnames(fit)` is exported (refs #1580, #1588).**
  StatsAPI `coefnames(::DrmFit)` returns the coefficient names in `coef(fit)`
  order, one string per element of `fit.theta`. Documented next to `coef` in
  the model-fitting reference, getting-started, and the R↔Julia rosetta.
