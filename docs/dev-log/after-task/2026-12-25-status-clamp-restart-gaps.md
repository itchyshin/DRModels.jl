# Gaps left in #936, #959, #1011 and #1470

## What changed

- #936, status: `convergence_status` read the size of the standard errors and of the gradient in the raw
  coordinates, so `y ~ year + year^2` with `year` near 2000 read `:degenerate` or `:not_converged` at the
  log-likelihood of the centred fit. When a scaled standard error is 50 or more, or the covariance is not
  positive definite, the fit now keeps the map to the model with every numeric predictor centred, and both steps are read there. The
  map comes from the designs that the Hessian guard already records (`_centring_map`). For the status only, a column
  that holds the square of another predictor counts as its square, where the terms allow it. The guard itself
  is unchanged, so `vcov` and the warnings are those of `main`.
- #936, limit: When rounding leaves no usable covariance (`year^2` over three years: the pseudo-inverse is wrong by 60%
  or more) the status is read as before, and the fit does not read `:converged` (`_centred_vcov_usable`).
- #936, `fit.converged`: On some routes (Gamma, Poisson, Binomial, Beta, NB2) rounding in `year^2` keeps the raw
  gradient above the optimiser's limit of 1e-8, and the line search stops at the optimum. The flag is now
  set when some standard error is at least 100 times the centred one, the Newton step of the centred model is at most `1e-3` standard errors
  and its covariance is positive definite. A `maxit` set by the user, a REML or MAP fit and a scale that ran off are left alone.
- #936, printout: `show` and `coeftable` tested the raw covariance, so a fit could read `:converged` and still print that
  the Hessian is not positive definite, with `NaN` errors. They now use the test of `convergence_status`; `check_drm` and
  `bridge_diagnostics` read `vcov_posdef`, `min_eigval` and `cond` from the same covariance when the map is kept. The
  printout had the same fault on `main` for bivariate `(1 | p | g)` fits in very different units; that is repaired too.
- #959: The Gamma animal, Gamma structured, Beta animal and shared two-field `sd(...)` routes warn when log `sigma`
  ends at -4 or 4. The Beta animal route was not in the earlier list and has the same clamp.
- #959, crossed Tweedie: The warning used -4 and 4 on a route whose limit is -8 and 8, and repeated for every inner fit.
  It now uses the limit of the route and is given once.
- #959, crossed `CumulativeLogit`: The route fits the model at every trial value of the cutpoints, and each fit could warn (121
  clamp warnings for one call). The search is now quiet and the final fit warns once.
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

A review found that the first version of the #936 change gave a false singular-Hessian warning and a slightly different
`vcov` for `tr + year + year2 + tr & year2` and for additive and dominance coding beside `year + year2`. After the fix, 120
Gaussian fits (6 models, 4 seeds, 5 ranges of years) were run on `main` and on this change and compared with the exact
covariance. `vcov`, log-likelihood and warnings are the same on both. 76 read `:converged` (0 on `main`); the covariance of these is at
most 17% off, relative to the variances, and none of them covers only three years. The new tests for this fail on the first version (7 checks for #936; 2 failures
and 1 error for the Tweedie warning).

A second review found the contradiction in the printout and the repeated `CumulativeLogit` warning. It also found that a Gaussian
model with `(1 | g)` often stops short with an uncentred quadratic. Simulated data, 240 rows, 24 groups, group SD 0.5, 20 data
sets per cell. The centred fit reads `:converged` in all of them:

| | years | below the centred optimum (more than 1e-6) | largest gap in log-likelihood |
|---|---:|---:|---:|
| `y ~ year + year^2 + x + (1 \| g)` | 5 | 17 | 0.35 |
| | 7 | 13 | 0.19 |
| | 9 | 13 | 0.16 |
| | 21 | 2 | 0.0001 |
| `y ~ year + year^2 + (1 \| g)` | 5 | 12 | 0.25 |
| | 7 | 4 | 0.19 |
| | 9 | 8 | 0.03 |
| | 21 | 1 | 0.06 |
| `y ~ year + (1 \| g)` | 5 to 21 | 0 | 0 |

The counts are the same on `main` and on this change. On this change each fit below the optimum reads `:not_converged` and the others read
`:converged`. `fit.converged` is `true` in all of them, on `main` too.

The new checks for the printout and the `CumulativeLogit` warning fail on the version before the second review: 6 failures for the
uncentred quadratic, 12 for the bivariate units, and 1 failure and 1 error for the warning.

The new and edited tests of the first version fail on `main`: 22 checks for #936, 10 failures and 20 errors for #959, 6 for #1011,
8 failures and 13 errors for #1470 (the errors are functions that do not exist there), and 1 in `test_gamma_relmat_sd_regression.jl`.

After the second review 195 test files passed on Julia 1.10 and 1.13, and 46 on 1.13 with this branch merged with `dr-repairs` (b1cbac2ac).

## Changed results

`convergence_status`, `is_converged` and sometimes `fit.converged` change for models with an uncentred predictor. A
bootstrap keeps refits by `fit.converged`, so it can keep more of them for such models. `multi_start` can keep a different start,
with a lower log-likelihood. The printout shows standard errors for fits where it withheld them. For fits that keep the map,
`min_eigval` and `cond` of `check_drm` describe the centred model. `test_gamma_relmat_sd_regression.jl` was edited to expect a second warning.

## Not covered

- The status differs from drmTMB's for these models until drmTMB has the same rule.
- Fits that end below the optimum of the centred fit are reported, not repaired. Centring the predictor repairs them. This is
  common for an uncentred quadratic with `(1 | g)`, also for Gaussian (table above).
- Fits with `se = false` get no map. Their status is read as before.
- Nor do fits with a withheld (NaN) standard error, for example when the SD of `(1 | g)` is estimated as zero. One Gamma fit
  of this kind read `:not_converged` where the centred fit, at the same log-likelihood, read `:boundary`.
- With an uncentred `year` near 2000, linear or quadratic, and `(1 | g)` with a true SD of zero, Poisson, NB2 and Gamma fits often
  stop with an `ArgumentError`, and Binomial fits end below the optimum. `main` does the same. Listed for a separate issue.
- `ZeroOneBeta()` with `relmat` stops with an `ArgumentError` unless `se = false`, on `main` too. Not fixed here.
- Failures when the response is very large or very small: listed for a separate issue, not fixed.
- The `_better_restart` sites in the route files keep the lowest objective only.
- Gamma and Beta routes that clamp at -15 and 15 have no warning.
- The full suite, the docs build, other Julia versions and other operating systems.
