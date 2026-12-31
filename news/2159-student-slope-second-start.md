- **`Student()` with independent random slopes is now fitted from two starts (#2159).** On
  near-Gaussian data, `y ~ x + (0 + x | g)` (and other independent `(1 | g)` / `(0 + x | g)`
  layouts with a slope, or with `marginal = :Laplace` `sd()` formulas) could stop at a random-effect
  SD of zero with a lower log-likelihood than drmTMB. The fit now runs a second, near-Gaussian start
  (larger `sigma` and `nu`) and keeps whichever result has the higher likelihood. These fits take
  roughly twice as long.
