- **`Student()` with independent random slopes is now fitted from two starts (#2159).** On
  near-Gaussian data, `y ~ x + (0 + x | g)` (and other independent `(1 | g)` / `(0 + x | g)`
  layouts with a slope, or with `marginal = :Laplace` `sd()` formulas) could stop at a random-effect
  SD of zero with a lower log-likelihood than drmTMB. The fit now runs a second, near-Gaussian start
  (larger `sigma` and `nu`) and keeps it only if its Laplace log-likelihood is higher; otherwise the
  first fit is kept. A first fit that is `:converged` (see `convergence_status`) is never replaced by
  one that is not, even if the second Laplace log-likelihood is higher. These fits take roughly twice
  as long.
