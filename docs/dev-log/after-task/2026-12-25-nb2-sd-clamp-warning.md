# NB2 `sd(...)` fits say when log `sigma` ends at its limit (#959)

## What changed

- A review of the #959 gaps found that three NegBinomial2 fitters could end past the clamp at log `sigma` = -4 without a
  message: `_fit_twofield_sd_laplace`, `_fit_nb2_animal_sd_laplace` and `_fit_nb2_animal_intercept_slope_laplace`. They
  take their size from `_nb2_laplace_setup`, which clamps it to `[exp(-8), exp(8)]`. A comment said that NB2 had no clamp
  there; it was wrong and is corrected.
- All three now call `_warn_laplace_clamp`, as the other sparse-Laplace NB2 routes do. The lower limit gives the
  NB2 message about the Poisson limit, the upper limit the general clamp message. One message per fit, none in bootstrap
  or profile refits.
- The Poisson-limit message said that past the clamp the objective is flat "but its dispersion gradient is not". These
  three routes use a numerical gradient, which is flat too, so that clause is removed for all routes.

## Evidence

Simulated data, 200 rows, 20 groups, Julia 1.13.1, before the change. Poisson counts: 6 of 18 fits (6 seeds, 3 models)
ended below -4 with `fit.converged` true, two of them near -41 and -52. Counts that are zero apart from three values of 100: all three models
ended between 14 and 17. None gave a clamp message.

`test/test_nb2_mean_sd_clamp_warning_959.jl` has 9 failures and 9 errors on the source before the change and passes after it.

After the change, the same kinds of data were also fitted with `relmat` (intercept; intercept and slope), `phylo`, `spatial` and
correlated `(1 + x | g)` formulas with `sd(...)`. Each of the 10 fits past a limit (5 low, 5 high) gave the message, and none of the
15 others did.

## Not covered

- The clamp, the estimates and `fit.converged` are as before. A fit at the limit can still have `converged` true.
- Gamma, Beta and BetaBinomial routes that clamp at -15 and 15 have no warning. Those limits need almost exact data to be
  reached. This was read in the source, not run.
- NB2 `(1 | g) + (0 + x | g)` without an `sd(...)` formula (`src/indep_slopes_laplace.jl`) clamps log `sigma` to [-10, 10] and has
  no clamp message. One of 6 Poisson data sets ended at -11.9 and gave only the general singular-Hessian warning. The Beta
  limit there is -15 and 15 (read only). Not changed here.
- NB2 `(1 + x | g)` without an `sd(...)` formula uses quadrature with a guard at -20 and 20. One of 4 Poisson data sets ended at
  -16.2 with `converged` true and no message about the Poisson limit. Not changed here.
- NB2 models on the mean that do have an `sd(...)` formula but use another fitter. A second review found this; these runs, on Julia 1.13,
  used underdispersed counts and counts that are zero apart from three values of 100. None gave a message that names the limit:
  - `(1 | g)` or `(0 + x | g)` with one `sd(...)` formula (`_fit_negbin2_sd_regression`, guard at -20 and 20): ended at -18.2, 557.7
    and 2335.7 with `converged` true, and no message at all with `se = false`. The review saw -21.7 to -43.8 on other data.
  - The same with `hu` (`_fit_negbin2_hu_sd_regression`, clamp at -20 and 20): ended at -51489 and -23.1.
  - Models fitted in `src/indep_slopes_laplace.jl` (clamp at -10 and 10): `(1 | g) + (0 + x | g)` or `(1 | g) + (1 | h)` with only one
    `sd(...)` formula, `(1 | g) + (0 + x | h)` with two, and independent effects with `marginal = :Laplace`. They ended between -9.0 and
    -14.0 (three of the five inside the clamp, but below the -8 that the unclamped NB2 routes treat as the Poisson limit) and
    between 22.1 and 24.7, with only the general Hessian message.
- So #959 stays open for these NB2 routes and the two without an `sd(...)` formula above.
- The full suite, the docs build and other operating systems.
