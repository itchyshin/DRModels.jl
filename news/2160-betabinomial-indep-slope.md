- **`BetaBinomial()` fits independent random slopes `(0 + x | g)`, alone or with intercepts (#2160).** The
  route is the Laplace approximation drmTMB uses.
  `bootstrap_summary`, `bootstrap_result`, `bootstrap_ci` and the default `simulate(fit; data)` refuse these
  fits by name, because they have no fresh random-effect draw; `simulate(fit; data, re = :zero)` works.
