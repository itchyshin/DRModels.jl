# SkewNormal with `(1 | g)`: the random-effect start follows the units of y (refs #2049)

## Cause

`_fit_indep_re_laplace` (`src/indep_slopes_laplace.jl`) started the random-effect log SD at `log(0.3)`
for every kind except Student. For SkewNormal the mean has an identity link, so that SD is in the units
of `y`. At `y * 1e-4` the start is about 3000 times the SD of `y`; the score of the log SD there is +20
(the number of groups), and BFGS ran to the -30 wall. `1e-5` and `1e-6` have the same bad start and got
back by luck. At `y * 1e6` the start is far too small, and the fit stopped with 0 iterations.

It is not a rescaling threshold. `_y_rescale_plan` covers Gaussian and Student only, and drmTMB's
`drm_rescale_plan` has the same two families. drmTMB starts this SD from the spread of the group means
of the residuals (`gaussian_mu_re_start`), which is in the units of `y`.

## Change

For the skew-normal kind the start is `log(0.3 * sd(residuals of the fixed-effects start))`. Other
kinds are untouched. The likelihood, the bounds and the status rules are untouched.

## Checks (Kohaku, Julia 1.12.7, one thread per process)

- `test/test_skewnormal_rescale_re_2049.jl`, the data of the issue at six units, against drmTMB
  01818d55: 12 of 36 fail before the change (`1e-4` and `1e6`), 36 of 36 pass after it.
- 24 simulated sets (12 groups of 12) at nine units from `1e-6` to `1e6`: 26 of 216 fits ended more
  than 1e-4 below the best log-likelihood of their set before the change, 0 of 216 after it.
- The issue's own script: scale 1, `1e-4` and `1e-6` all read `:converged` at log-likelihood -228.227830
  (plus the unit shift; 2534.874282 at `1e-4`), with log SD -1.19380, -10.40415 and -15.00932.
- Existing tests that use `SkewNormal()`, the response rescaling or the shared Laplace spine: every file
  passes (33 files with the new one, each in its own process). The full suite was not run.

## Not covered

- When the group variance is estimated as zero (1 of the 24 sets), the log-likelihood agrees in all
  units but the status does not (`:boundary`, `:degenerate` or `:not_converged`). The search bound
  -30 on the log SD is absolute. This was so before the change.
- `Student()` with `sd(g) ~ z` has its own absolute start (`src/student.jl`, `log(0.5)`). One of 21
  fits (3 sets, 7 units) stopped 0.003 below the maximum, at `1e-6`, and read `:not_converged`.
