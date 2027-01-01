- **Bivariate Gaussian with an ordinary correlated random intercept.**
  `bf(mu1 = y1 ~ x1 + (1 | p | g), mu2 = y2 ~ x2 + (1 | p | g), ...)` with
  `Gaussian()` now fits a 2x2 group-level covariance (two SDs and a group
  correlation) separate from the residual `rho12`. Read it as `fit.ranef.Sigma_g`
  or through the `:groupcov` log-Cholesky block. The two means may have different
  fixed-effect designs. `sigma1`, `sigma2`, and `rho12` may have covariates.
  `method = :REML` is supported. Rows with a missing response are dropped by
  default, as in drmTMB. Measured against drmTMB 0.8.1 (ML, REML,
  `rho12 ~ x1`, `sigma1 ~ x1`, missing responses): log-likelihood within 1e-4,
  fixed effects within 1e-3 of the R SE, SEs within 1e-3 relative. Row
  `weights`, partly observed rows (`miss_control(response = "include")`) and a
  pair of random intercepts on `sigma1` and `sigma2` were added later, see the
  #1409 entry. Still refused with a clear error: a pair on the means together with
  one on the sigmas, one-sided or unlabelled `(1 | g)` terms, `(1 + x | p | g)`,
  known `V`, `priors`, and Student-t / lognormal bivariate families.

  After independent review: the objective no longer throws when a line-search
  trial overflows (the fit crashed with "matrix contains Infs or NaNs" at about
  1200 rows, ML and REML); `simulate(fit; data)` and the parametric bootstrap now
  draw fresh group effects from the fitted 2x2 group covariance (the bootstrap
  used to refit group-free data, giving intervals that were far too narrow);
  `tree`, `K`, `A`, `coords` and `spatial_range` are refused on this route; the
  group-covariance coefficients are named `Sigma_g:L11/L21/L22`.
  `fitted(fit)` and `residuals(fit)` include the fitted group effects by default.
  Use `re = :zero` for population-level fitted values and residuals.

  After a second independent check (23 December 2026):
  - **The fit no longer depends on the units of the responses.** The starting
    group SDs were fixed numbers (0.5 and 0.2) whatever the units. With `y1 * 100`
    and `y2 * 0.01`, 27 of 30 ML fits and 28 of 30 REML fits stopped at a wrong
    optimum with group correlation +1 or -1, up to 21.5 log-likelihood units
    below the right one, with `fit.converged = true`. The fit now works in
    internal units: each response is centred on its ordinary least-squares fit
    and divided by the root mean square of those residuals. The coefficients,
    the log-likelihood (ML and REML) and the covariance matrix are transformed
    back exactly. A `sigma1` or `sigma2` formula without an intercept cannot
    absorb a change of units, so that response is centred but not rescaled.
    Fits of data in ordinary units reach the same optimum as before, but the
    numbers are not bit-identical to the previous ones.
  - **A mean far from zero no longer costs digits.** The responses were centred
    only when one sat more than 100 residual SDs from zero, and that SD included
    the group variance. Repeatable data with a mean of 20 to 90 lost digits and
    read `:not_converged`: 26 of 36 fits with a group SD of 1, a residual SD of
    0.05 or 0.1 and a mean of 20 or 50. The responses are now always centred,
    and all 36 read `:converged`. Still open: very repeatable data read
    `:not_converged` whatever the mean, starting at a residual SD of about
    0.003 of the group SD. Measured with group SDs 1 and 0.9, 6 data sets and 5
    means (0 to 1e4) per cell. Residual SD 0.001: 100 groups of 8 to 12 rows,
    30 of 30 ML and 29 of 30 REML fits; 60 groups of 3 rows, 26 of 30 ML and 11
    of 30 REML. Residual SD 0.003: 100 groups, 19 of 30 ML and 1 of 30 REML; 60
    groups, none. Residual SD 0.01 and above: none of 480. The optimiser does
    not reach its gradient tolerance there (`fit.converged` is `false`); the
    log-likelihood itself agreed to 6e-7 across the five means.
  - **Bivariate `LogNormal()` with `(1 | p | g)` is now refused by name**, in
    `drm` and through the R bridge. It used to fit, and `simulate`, the
    bootstrap and the fitted median were wrong for it.
  - **`re_sd(fit)` returns the two group SDs** as `:g_mu1` and `:g_mu2` for a
    grouping factor `g` (it returned an empty dictionary). They are the square
    roots of the diagonal of `vc(fit)[:g]`, each in the units of its response.
    `convergence_status` now reads these SDs and the standard error of the
    group covariance relative to the SD of each response, so the status does
    not change with the units either; a group SD below 1e-4 of the response SD
    now reads `:boundary`.
  - **One row in every group:** the fit is now refused unless at least two of
    `sigma1`, `sigma2` and `rho12` change over rows. A covariate on only one of
    them leaves a line of equally good splits between the group covariance and
    the residual covariance; that case used to fit. It is also refused when the
    covariates take too few distinct values (`k` distinct rows cannot fix more
    than `3k` variance parameters, so two-level covariates on `sigma1` and
    `sigma2` are not enough). Both conditions are needed but may still not be
    enough: with `sigma1 ~ x1` and `rho12 ~ x1` on data whose true `rho12` is
    constant, 8 of 8 fits read `:boundary` or `:not_converged`. Such a fit runs
    and `convergence_status` reports it.

  After a third check (23 December 2026):
  - **A covariate in large units no longer costs standard errors.** The second
    check's change of units turned the covariance matrix back without telling
    the Hessian guard, so a provisional flag of the guard was never removed.
    With a covariate such as body mass in g or elevation in m, good fits lost
    standard errors (NaN), the remaining ones were slightly too small, and the
    status read `:degenerate`. Measured on 60 groups, 6 data sets per cell,
    fits with NaN standard errors before and after: `x1` = 4000 +- 1000 with
    intercept-only `sigma1`, `sigma2`, `rho12`, ML 6 and 0, REML 0 and 0; with
    covariates on all three, ML 6 and 0, REML 6 and 0. `x1` = 2500 +- 800: 1, 0,
    6, 6 before and 0 in every cell after. `x1` = 20000 +- 5000: 6, 0, 6, 6
    before and 0 after. The log-likelihood and the estimates were right
    throughout. Not changed: with covariates on `sigma1`, `sigma2` and `rho12`
    in such units some ML fits stop early and read `:not_converged` (5 of 18
    here), and a covariate with an SD of 1e-4 or 1e-5 reads `:degenerate` (48 of
    48), as before the second check.
  - **The status no longer depends on the units of the responses.** The rule
    for the size of the gradient was absolute. On 60 data sets, two models and
    six unit choices the estimates agreed, but with `y1 * 1e6` and `y2 * 1e-6`
    the status of 22 of 120 ML fits and 11 of 120 REML fits differed from that
    in the original units, with `y1 * 1e-8` and `y2 * 1e8` that of 95 of 120 ML
    fits, and with `y1 * 1e-10` that of 115 of 120. `convergence_status` now
    judges the gradient of this model in the internal units of the fit. After
    the change the status is the same for all six unit choices in 120 of 120 ML
    fits and 120 of 120 REML fits; the log-likelihood (with its Jacobian)
    agrees to 1.3e-10, and among the fits that read `:converged` the
    coefficients agree to 1e-7 of a standard error. The status now rests on a
    Newton step in standard errors, which has no units (see the #1798 entry);
    every status count in this entry was measured before that change.
  - **A response that its mean model fits exactly is refused by name** (a
    constant column, or an exact linear function of the predictors). There is
    no residual or group variance to estimate for it. Before, a constant `y1`
    under REML could return -1e18 as its log-likelihood, and an exactly linear
    `y1` under REML read `fit.converged = true` with status `:boundary`. A
    response with a real spread far below its mean is not refused.

