- **`simulate(fit, newdata)` names the keyword form (refs #1600).**
  It threw a bare `MethodError`; it now throws an `ArgumentError` that points
  to `simulate(fit; newdata = newdata)`. The keyword form is unchanged.
