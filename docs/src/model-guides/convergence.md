# Improving convergence

!!! note "Status — Stable"
    Mirrors drmTMB's [Improving convergence](https://itchyshin.github.io/drmTMB/articles/convergence.html). A practical guide to checking and improving a fit in **DRModels.jl**, built around the [`check_drm`](@ref) diagnostic.

The optimiser and stopping tests depend on the fitted route. Use this page
when a fit reports a numerical problem, and to distinguish an early stop from
a model sitting at the edge of its parameter space.

## Step 1 — check the fit

Every fit carries a convergence flag and a covariance matrix for its
estimates (on most routes the inverse of the observed information).
[`check_drm`](@ref) bundles the useful diagnostics into one report:

```julia
using DRModels
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data = dat)
check_drm(fit)
```

The report is a `NamedTuple`:

- `convergence_status` reports `:converged`, `:not_converged`, `:boundary`, or `:degenerate`.
  `converged` is `true` exactly when this status is `:converged`, matching
  [`is_converged`](@ref). The raw optimiser flag is `fit.converged`.
- `max_abs_grad` — `max|∇nll|` at the solution, the largest slope of the
  negative log-likelihood. Near a clean interior optimum this is ≈ 0; a large
  value means the optimiser stopped early.
- `grad_source` — how `max_abs_grad` was obtained. `:none` or `:unavailable`
  means no gradient could be computed, so `max_abs_grad` is `NaN` and the
  gradient was not checked at all.
- `vcov_posdef` — is the covariance positive-definite? When this is `false`,
  some parameters have no finite standard error (drmTMB's `sdreport` returns all
  `NaN` in exactly this situation).
- `min_eigval` / `cond` — the smallest eigenvalue and the condition number of the
  covariance. A near-zero `min_eigval` flags a direction the data barely
  constrain (a variance pinned near zero, two confounded coefficients).
- `ok` combines the raw convergence/nondegeneracy check, a small available
  gradient, a positive-definite covariance, and no fixed-effect rank deficiency.
  The gradient condition is skipped when unavailable or for penalised MAP fits.
  This summary differs from `is_converged`: `ok` can be `true` at a variance
  boundary or when the status flags inflated standard errors. Read both fields.

!!! warning "Read the status as well as the raw flag"
    `fit.converged = true` says the optimiser's stopping rule was met. It does
    not prove an interior, identified maximum. `is_converged(fit)` additionally
    checks the public convergence status and returns `false` at `:boundary`
    or `:degenerate`, including detected variance/correlation boundaries and
    non-finite or inflated standard errors when uncertainty was computed.
    These checks are numerical diagnostics, not a model-adequacy test. Read
    `max_abs_grad`, `grad_source`, the covariance checks, and the fitted
    parameter values together.

[`convergence_info`](@ref) returns the status with the values it was decided on:

```julia
convergence_info(fit)
```

- `max_gradient` is the largest distance, in standard errors, that one more Newton step would
  move any parameter. The fit is `:not_converged` when it is above `0.001`. This number does not
  depend on the units of the response or the covariates, or on the number of observations, so it can
  be read the same way for every fit. `max_abs_grad` above is the raw slope and does depend on them.
- `boundary_params` names each parameter at a boundary and the kind of boundary.
- `pd_hessian` is `missing` when standard errors were not computed.

drmTMB uses the same rule and the same names.

## Step 2 — read the failure mode

A non-`ok` report is information, not necessarily an error.

### A variance at the boundary

If a random-effect SD or a scale parameter is estimated near zero, the
likelihood flattens in that direction: `min_eigval` is tiny and the gradient may
not reach zero. This can be the MLE when the data provide little information
about that variance component. Do not assume the other parameters' Wald
standard errors remain reliable; inspect their own identification and
covariance diagnostics. A profile interval avoids the quadratic Wald
approximation, but its likelihood-ratio calibration is still asymptotic and
boundary likelihood-ratio limits can be nonstandard [Self and Liang
(1987)](https://doi.org/10.1080/01621459.1987.10478472).

When the fit flags a coordinate as flat (the warning names it as
`flat_coordinates`, and `bridge_diagnostics(fit).boundary` lists it), `vcov(fit)`
holds `NaN` in that coordinate's row and column, and the other coordinates are
inverted without it. `stderror(fit)` and the Wald interval are `NaN` there (every
standard error is `NaN` when every coordinate is flagged). `NaN` means that no number
was computed for a coordinate flagged at a boundary; `Inf` is kept for an estimate that
itself diverges (complete separation), an aliased design column, and a covariance that
was skipped or failed. Predictions and ratios that do not use the flagged coordinate
keep their standard errors. The flag does not depend on units: a coefficient on a
covariate, or a location coefficient measured in units of the response, is not flagged
because its covariate or response is in large or small units, and a log scale is not
flagged because the spread of the data is small. A coefficient on a covariate in a log or
logit block (for example the slope of `sigma` in a negative binomial fit) is judged per
unit of its own covariate. A random-effect log SD at or
below -8 (an SD of about 3e-4 or less) stays flagged whenever the matrix flagged it. `issymmetric` and `eigvals` on the full `vcov` then give
`false` or an error, so call them on the unflagged block. Use a profile or bootstrap
interval for the flagged parameter. A fit with a flagged coordinate has a covariance that
is not finite, so `convergence_status(fit)` is `:degenerate` (`:boundary` when the only
flagged coordinates are random-effect SDs at zero and the rest of the covariance is
finite, positive definite and not inflated). Older versions inverted the flat
coordinate with a pseudo-inverse and could report `:converged` for such a fit.

One limit: with an aliased column in the fixed-effect design (for example `y ~ x + x2` with
`x2 = 3x`) the aliased coefficient is flagged by name, but the standard error of the
coefficient that is kept comes from a pseudo-inverse and changes with the units of `x`.
Drop the aliased column before fitting.

On the independent-term Laplace route (`(1 | g) + (0 + x | g)` for the non-Gaussian
families) the objective rejects any trial point whose log SD is below -30 or above
30. If the best fit runs to the lower end, the SD is zero for every practical
purpose and the likelihood is flat in that direction (drmTMB follows the same
ridge much further out, to a log SD near -111). Such a fit is reported as
`convergence_status(fit) === :boundary`, with a warning. The optimizer flag is
`false` there, and the reported log-likelihood can be a little below drmTMB's.
Do not read its Wald standard errors. To test the variance against zero use
[`lrt_boundary`](@ref) with a reduced fit that drops the term (a 50:50
chi-bar-square mixture, not a plain chi-square). The reduced fit must use the same
marginal approximation as the full fit: drop the term but keep another
independent term, as in `(0 + x | g)` alone. A profile interval,
`confint(fit; method = :profile)`, may not converge on a fit at the wall.

This advice applies to variance components estimated at zero. A Student-t
shape parameter near its infinite-`nu` Gaussian limit is a different
identification problem: the data may weakly distinguish large values of `nu`.
A univariate or bivariate `Student()` fit whose fitted `nu` exceeds 1000 in
every row (`1 / nu < 1e-3`, with valid fit geometry) is reported as
`:boundary`, with `(name = "nu", kind = :gaussian_limit)` in
`convergence_info(fit).boundary_params`. If its standard error is zero or
non-finite, do not interpret the Wald interval; the optimizer flag alone does
not make that uncertainty reliable. Compare with a Gaussian fit when it answers
the same question, and use a profile or bootstrap interval only when the target
and evidence support it.

Keep curvature and Hessian diagnostics separate from that `:gaussian_limit`
boundary classification. Along the flat large-`nu` ridge — including for
residual bivariate `Student()` fits (`biv_student`) — `hessian(fit)`,
`convergence_info(fit).pd_hessian`, the Newton step in standard errors
(`max_gradient`), and the guarded `vcov(fit)` are evaluated at the fit's own
parameter vector and depend on the evaluated degrees of freedom `nu` and
nuisance coordinates (such as the scale parameters and the guarded `rho12` link
coordinate `rho = RHO_GUARD * tanh(eta_rho)`). Two fits or engines can match
closely in log-likelihood yet stop at different large finite `nu` values where
one point still yields a positive-definite Hessian and a finite Newton step
while a larger `nu` loses positive definiteness or drops `nu` as flat. At the
Gaussian limit, `(name = "nu", kind = :gaussian_limit)` in `boundary_params`
is the comparable diagnostic; a `pd_hessian == true` flag at one evaluated `nu`
does not establish usable `nu` information or contradict `pd_hessian == false`
at another stop along the ridge.

### Confounded predictors

A near-singular covariance with a large `cond` usually means two columns of a
design matrix are nearly collinear (e.g. an intercept and a centred covariate
that is almost constant). Re-centre or drop one; refit.

An *exactly* aliased column is a different case: `sigma ~ 1 + x + z` with
`z = 2x + 1`, or a duplicated column, leaves the likelihood flat along the alias
direction, so the coefficient is not identified at all. `drm` (Gaussian
location-scale route) checks the rank of each parameter's fixed-effect design
once, warns with `fixed_effect_rank_deficiency` naming the parameter block and the
aliased coefficients, and reports `is_converged(fit) == false`. The aliased
coefficients' standard errors are `NaN`, and `check_drm(fit).ok` is `false` with the
blocks listed in `check_drm(fit).fixed_effect_rank_deficiency`. The log-likelihood
and the identified coefficients are unchanged (the covariance is still the
pseudo-inverse); drop or recode the aliased column and refit. This matches
drmTMB's `convergence_status() == "degenerate"` for the same designs.

A predictor that takes one value on every row used in the fit is the simplest case:
next to an intercept its effect cannot be estimated. The warning then says that the
predictor never varies. This includes a predictor that varies only on rows dropped
for a missing response. In an `sd()` formula it is an error, not a warning, and the
message names the predictor.

### Stopped early

If `converged` is `false` but `max_abs_grad` is still sizable, the optimiser ran
out of iterations rather than hitting a boundary. A smaller `g_tol` will not help:
it is the gradient size at which the optimiser may stop, so tightening it makes
stopping harder, not easier. To raise the iteration cap or supply starting
values, pass one `DRMControl` (the names follow drmTMB's `drm_control()`):

```julia
f = bf(@formula(y ~ x), @formula(sigma ~ x))
fit = drm(f, Gaussian(); data = dat, control = DRMControl(maxit = 2000))

# Start from another fit's estimates, or try five starts and keep the best:
fit2 = drm(f, Gaussian(); data = dat, control = DRMControl(start = coef(fit)))
fit5 = drm(f, Gaussian(); data = dat, control = DRMControl(multi_start = 5))
control_info(fit5).start_logliks     # one log-likelihood per start
control_info(fit5).starts_agree      # false (and a warning) if they disagree
```

The kept start is the one with the highest log-likelihood among those that
converged with a positive-definite Hessian. Only when there is no such start is a
converged start at a flat or singular point kept, and only when none converged the
best of the rest. So the kept log-likelihood can be lower than another one in
`start_logliks`; compare them before you report the fit.

`maxit`, `start` and `multi_start` work on the fixed-effect routes of the
univariate families, and on a model with one random intercept `(1 | g)` on the
mean and no other random term for `Gaussian` (ML or REML), `Poisson` (ML),
`NegBinomial2`, `Gamma`, `Beta`, `LogNormal`, `Student` and `Binomial`, on the
default fitting route. There the first start of
`multi_start` is the default fit itself. This holds whatever the units of the
response. A default Gaussian ML fit of a response whose SD is outside 0.01 to
100 runs on a rescaled copy and is mapped back, and with these fields the
random-intercept fit does the same: `start` is given on the scale of the data,
and so are the starts and log-likelihoods in `control_info(fit)`. REML fits are
not rescaled, with or without these fields. On any other model with a random,
structured or `meta_V` term (and on bivariate models) they are refused with an
`ArgumentError` before fitting, although drmTMB's `drm_control(multi_start =)`
accepts them there (#1219). You can request `:lbfgs` or `:bfgs` directly on the
fixed-effect primary ML fits. Hold the model, data and internal-scale start fixed when
comparing methods:

```julia
base = drm(f, Gaussian(); data = dat)
x0 = coef(base)
lb = drm(f, Gaussian(); data = dat,
         control = DRMControl(optimizer = :lbfgs, start = x0))
bfgs_fit = drm(f, Gaussian(); data = dat,
         control = DRMControl(optimizer = :bfgs, start = x0))
control_info(bfgs_fit).requested_optimizer   # :bfgs
control_info(bfgs_fit).actual_optimizer      # :bfgs
control_info(bfgs_fit).optimizer_runs        # every attempted start and native stopping result
```

`optimizer = :default` retains the route's current method and restart policy.
Gaussian ML with one mean random intercept `(1 | g)` also accepts `:lbfgs` or
`:bfgs`; its data-driven start, conditional restart, exact-gradient check and
boundary tie rule still apply. Its own two starts are reported separately in
`optimizer_runs`, and `selected_optimizer_stage` names the one retained.
`maxit`, `start` and `multi_start` are available on this random-intercept route with
`optimizer = :default` only, not together with an explicit method. Gaussian selection requires the ordinary ML route with
`algorithm = :auto`, and refuses alternate integration, imputation or
profiling options. Other random, structured, bivariate and REML routes refuse
an explicit optimizer by name. `profile_result`, `confint(...; method = :profile)`
and fit-based `bootstrap_result`, `bootstrap_summary` and `bootstrap_ci` refuse
fits with an explicit optimizer choice before starting any refit; they cannot
yet forward the selected method. Refit with `optimizer = :default` to use those
inference routes. Wald intervals remain available when standard errors were
computed. Solver agreement alone does not establish
parameter identification.

SkewNormal fixed-effect fits restart on their own. The slant can have two or three
local optima, so after the default start the fit also runs from four fixed starts.
A start replaces the fit so far only if Optim reports convergence, its
log-likelihood is higher by more than 1e-5, and the estimate is an interior optimum
(positive definite Hessian, finite standard errors, none inflated). An accepted replacement
has a higher log-likelihood and passes the convergence and interior checks. If no
replacement qualifies, the original fit is retained and may itself be unconverged
or degenerate. The restarts use no random numbers and are skipped when `control`
sets `start`, `multi_start`, `maxit` or `optimizer`. The additional starts increase
computation time. The multi-start procedure does not guarantee a global optimum.
A large slant estimate (above about 20) with a standard error of similar size means
the likelihood is flat in the slant; it occurs with or without the restarts.
`fit.scales[:q2_restarts]` records what happened.

`se = false` works on every route:

```julia
fit = drm(f, Gaussian(); data = dat, control = DRMControl(se = false))
H = hessian(fit)                    # observed information, `coef(fit)` order
inv(H)                              # the covariance, computed later
g = gradient(fit)                   # ≈ 0 at the optimum
g' * (H \ g)                        # scaled Newton decrement: a stationarity audit
```

`gradient` and `hessian` are of the negative log-likelihood the
optimiser minimised, in the same order and on the same scale as `coef(fit)`.

### Parameter values the optimiser refuses

Two groups of fits treat some valid parameter values as out of range, because the
calculation loses accuracy there. This is a numerical limit, not a statistical one, so an
estimate that belongs in such a region cannot be reached.

- **Gaussian and LogNormal `phylo(1 | species)` on the mean with a constant `sigma`, sparse route (the default).** The
  objective returns a penalty (`1e18`) when `sigma` is less than about 1.2e-4 times the
  phylogenetic SD, or when the log of either SD is 50 or more in absolute value. Below that ratio
  the log-likelihood is a small difference of large numbers and can even change sign. Data with
  almost no residual variation around the tree are affected.
- **Coupled location-scale fits of NegBinomial2 and Gamma, `(1 | p | g)` on both the mean and
  `sigma`.** Every row must have a mean predictor strictly inside ±30, and a `sigma` predictor
  strictly inside ±15 for NegBinomial2 (log `sigma`) or ±30 for Gamma (the log shape). A set of
  parameters that puts one row outside is refused. That includes a row on which the random effects
  have no influence, although its likelihood could be computed.

What helps depends on the limit.

**Sparse phylogenetic mean fits.** A fit stopped by the first limit has a ratio of `sigma` to the
phylogenetic SD of about 1.2e-4. It can still report `is_converged(fit) == true`; the signs are a
warning that `sigma` is at its lower boundary, and `NaN` standard errors. Rescaling the response
does not help, because it multiplies both SDs and leaves their ratio as it was.

- *Gaussian, and all tips of the tree at the same distance from the root:* refit with
  `algorithm = :gls`. This dense route fits the same model without this limit. It works with a full
  species-by-species matrix, so it suits small and moderate trees.
- *LogNormal on such a tree:* `LogNormal()` does not accept `algorithm`. Fit `log(y)` with
  `Gaussian()` and `algorithm = :gls`. The coefficients and SDs mean the same. The log-likelihood is
  that of `log(y)`; subtract `sum(log.(y))` to compare it with a LogNormal fit.
- *Tips at different distances from the root:* `algorithm = :gls` scales the tree to a correlation
  matrix, which is a different model there. It does not replace the default fit.

**Coupled NegBinomial2 and Gamma fits.** Use a simpler model for `sigma`, and check predictors that
take extreme values in a few rows. A Gamma response can also be rescaled, which moves only the mean
predictor; counts cannot be rescaled. Standardising a predictor can help the search, but it does
not change the fitted predictor of any row, so it cannot bring an estimate inside the limit.

## Step 3 — scale and standardise

Check conditioning first. Two cheap fixes:

- **Standardise covariates.** Predictors on wildly different scales make the
  Hessian ill-conditioned. Centre and scale continuous covariates before fitting.
  With an uncentred predictor such as `year` or `year + year^2` the optimiser can also stop
  below the optimum or stop with an error. An uncentred `year + year^2` beside `(1 | g)` often
  stops short, also for `Gaussian`: the fit then reads `:not_converged` although
  `fit.converged` is `true`. Centring `year` fixes it.
- **Use ML for model comparison.** ML is the default and is comparable across
  fixed-effect structures; REML likelihoods are not. Keep ML when selecting
  models with [`aic`](@ref) / [`bic`](@ref).

## Comparing logLik with drmTMB or glmmTMB (#943)

For a `sigma ~ x + (1 | g)` model on `NegBinomial2()`, `Gamma()` or `Beta()`, the
default `:LA` route integrates the random intercept by adaptive Gauss-Hermite
quadrature. drmTMB and glmmTMB use the TMB Laplace approximation, so the two
log-likelihoods are **not comparable**: do not compare `loglik`, `aic` or an LRT
across the engines for these models. The estimates agree closely; the gap is the
integration convention, not a different optimum. Measured on lme4 `grouseticks`,
NB2 `ticks ~ year + height100 + (1 | brood)`:

| `sigma` formula | DRModels.jl default `:LA` | drmTMB / glmmTMB (TMB Laplace) |
|---|---|---|
| `sigma ~ year` | -888.350 | -888.885 |
| `sigma ~ 1` | -889.612 | -890.203 |

With `sigma ~ 1`, `marginal = :Laplace` reproduces the drmTMB value
(-890.2035). That route does not accept a non-constant `sigma`, and a
TMB-convention Laplace for `sigma ~ x + (1 | g)` is not planned for now, so
the comparison is not available for those models.

## The phylogenetic engine

The verified q=4 phylogenetic location–scale engine has its own mode-finder
(sparse augmented-state Laplace with an exact sparse gradient). Two notes specific
to it:

- **Off-diagonal initialisation.** Starting the cross-covariance Cholesky away
  from zero (the `lc3`/`lc7` entries) avoids a saddle near the diagonal start.
- **The Watanabe-singular boundary.** When a per-axis phylogenetic variance is
  near zero the model sits at a singular point; the optimiser flags the plateau
  rather than chasing a flat ridge. This matches drmTMB's behaviour (it reports
  "false convergence") — both engines are correct; the geometry, not the
  optimiser, is the limiting factor.
