- **Bootstrap calls on a fit say that `data =` is needed (refs #1576).**
  `bootstrap_ci(fit)`, `bootstrap_summary(fit)` and `bootstrap_result(fit)` without
  `data` now throw an `ArgumentError` that names the missing argument, instead of
  an `UndefKeywordError`.
