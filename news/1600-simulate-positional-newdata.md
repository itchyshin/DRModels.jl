- **`simulate(fit, ...)` positional calls name the keyword form (fixes #1600).**
  Positional arguments beyond `fit` previously threw a bare `MethodError`; they
  now throw an `ArgumentError` pointing to `simulate(fit; data = data)` (marginal
  draws with fresh random effects) vs `simulate(fit; newdata = newdata)`
  (population-level, `re = :zero`) on random-effects fits, `simulate(fit)` on
  temporal fits, `simulate(fit; newdata = newdata)` on fixed-effect fits, and
  `simulate(fit; nsim = ...)` for positional integer counts. The keyword form is
  unchanged.
