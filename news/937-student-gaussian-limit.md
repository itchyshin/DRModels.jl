- **`Student()` fits with `(1 | g)` or `(1 + x | g)` try a second start when `ν` runs off to the Gaussian limit (#1208, #937).**
  On `Reaction ~ Days + (1 | Subject)`, `sigma ~ Days` (sleepstudy) the single
  start slid to `ν ≈ 1.3e12` (logLik −891.912, the Gaussian fit), while the
  heavy-tailed optimum is −887.513 at `ν ≈ 4.6`. These routes now restart once
  from `ν = 4`, with the random-effect SDs at half the residual SD, when the first
  run ends with `ν` above 1000 in any row or has not converged, and keep the
  better result. Other fits do not change. `marginal = :Laplace` and the
  fixed-effects-only route have no second start yet; a fit that stops at the limit
  there is reported as `:boundary`, not as converged.
