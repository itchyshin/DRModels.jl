# Gaps left in #936, #959, #1011 and #1470

## What changed

- #936, status: `convergence_status` read the size of the standard errors and of the gradient in the raw
  coordinates, so `y ~ year + year^2` with `year` near 2000 read `:degenerate` or `:not_converged` at the
  log-likelihood of the centred fit. When a scaled standard error is 50 or more, or the covariance is not
  positive definite, the fit now keeps the map to the model with every numeric predictor centred, and both steps are read there. The
  map comes from the designs that the Hessian guard already records (`_centring_map`). A column that holds the
  square of another predictor counts as its square.
- #936, `fit.converged`: On some routes (Gamma, Poisson, Binomial, Beta, NB2) rounding in `year^2` keeps the raw
  gradient above the optimiser's limit of 1e-8, and the line search stops at the optimum. The flag is now
  set when some standard error is at least 100 times the centred one, the Newton step of the centred model is at most `1e-3` standard errors
  and its covariance is positive definite. A `maxit` set by the user, a REML or MAP fit and a scale that ran off are left alone.
- #959: The Gamma animal, Gamma structured, Beta animal and shared two-field `sd(...)` routes warn when log `sigma`
  ends at -4 or 4. The Beta animal route was not in the earlier list and has the same clamp.
- #1011: `drm_bridge_objective_at` refuses unknown option keys through the check that `drm_bridge` uses.
- #1470: Restarts are ranked: converged with a positive-definite Hessian, converged without one, not converged. The
  objective decides within a rank. It applies to `DRMControl(multi_start)` and the four location-only diagnostics.
- Docs: Two pages repeated what drmTMB's residual help said before drmTMB#1568.

## Evidence

270 simulated uncentred quadratics (9 model types, year ranges 6 and 20, 15 data sets each), Julia 1.13.1:

| | `main` | this change |
|---|---:|---:|
| Same log-likelihood as the centred fit, which reads `:converged` | 232 | 232 |
| of these, read `:converged` | 0 | 232 |
| Below the centred optimum (0.0005 to 10 log-likelihood units) | 21 | 21 |
| of these, read `:converged` | 0 | 0 |
| Error from the line search (`AssertionError: B > A`) | 1 | 1 |

The other 16 are NB2 fits whose centred fit is itself `:degenerate`.

The new and edited tests fail on `main`: 22 checks for #936, 10 failures and 20 errors for #959, 6 for #1011,
8 failures and 13 errors for #1470 (the errors are functions that do not exist there), and 1 in `test_gamma_relmat_sd_regression.jl`.

## Changed results

`convergence_status`, `is_converged` and sometimes `fit.converged` change for models with an uncentred predictor. A
bootstrap keeps refits by `fit.converged`, so it can keep more of them for such models. `multi_start` can keep a different start,
with a lower log-likelihood. `test_gamma_relmat_sd_regression.jl` was edited to expect a second warning.

## Not covered

- The status differs from drmTMB's for these models until drmTMB has the same rule.
- Fits that end below the optimum of the centred fit are reported, not repaired. Centring the predictor repairs them.
- Fits with `se = false` get no map. Their status is read as before.
- Failures when the response is very large or very small: listed for a separate issue, not fixed.
- The `_better_restart` sites in the route files keep the lowest objective only.
- Gamma and Beta routes that clamp at -15 and 15 have no warning.
- The full suite, the docs build, other Julia versions and other operating systems.
