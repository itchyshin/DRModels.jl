- **`Student()` with `(1 | g)` and `marginal = :Laplace` now tries a second start when `ν` runs off to the Gaussian limit (refs #937).**
  On `Reaction ~ Days + (1 | Subject)`, `sigma ~ Days` (sleepstudy) the single
  start stopped at `ν ≈ 1e13` (logLik -891.912, the Gaussian fit). The route now
  makes the same second start as the default route (`ν = 4`, random-effect SD at
  half the residual SD) when `ν` is above 1000 in any row or the first run has not
  converged, and keeps the better result. This replaces the note in the earlier
  entry that `marginal = :Laplace` had no second start.
