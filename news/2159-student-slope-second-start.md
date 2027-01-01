- **`Student()` with independent random slopes is now fitted from two starts (#2159).** On
  near-Gaussian data, `y ~ x + (0 + x | g)` (and other independent `(1 | g)` / `(0 + x | g)`
  layouts with a slope, or with `marginal = :Laplace` `sd()` formulas) could stop at a random-effect
  SD of zero with a lower log-likelihood than drmTMB. Now, when the first fit is not `:converged`
  (see `convergence_status`), the fit runs a second, near-Gaussian start (larger `sigma` and `nu`)
  and keeps it only if its Laplace log-likelihood is higher; those fits take roughly twice as long.
  A `:converged` first fit is always kept, and no second start is run for it, even where a second
  start would reach a higher value.
