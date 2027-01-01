# Rosetta — R ↔ Julia

DRModels.jl is the Julia twin of [drmTMB](https://itchyshin.github.io/drmTMB/), so the
modelling grammar is intentionally parallel: the same `bf()` formula bundle, the
same distributional-parameter names, the same structured-effect markers. This
page is a side-by-side phrasebook for translating a drmTMB (R) call into DRModels.jl
(Julia).

Three differences cover almost everything:

| | drmTMB (R) | DRModels.jl (Julia) |
|---|---|---|
| **Fit verb** | `drmTMB(bf(...), family = ...)` | `drm(bf(...), Family(); data = ...)` |
| **Family** | lower-case function — `gaussian()` | capitalised struct — `Gaussian()` |
| **Scale parameter** | `sigma` | `sigma` (never `tau`) |

!!! note "On the R column"
    The R snippets show drmTMB's grammar (which itself mirrors **brms**). The
    family-constructor and S3 method spellings here were reconciled (2026-06-03)
    against drmTMB's exported interface; the
    parameterisations (e.g. Beta `φ = 1/σ²`) match, except where a row below says otherwise (the spatial range). drmTMB reuses the base-R
    `stats` families (`gaussian()`, `poisson()`, `Gamma()`, `binomial()`) rather
    than redefining them. This page is maintained from the Julia side.

## The fit call

```r
# R — drmTMB
fit <- drmTMB(bf(y ~ x, sigma ~ x), family = gaussian(), data = dat)
```

```julia
# Julia — DRModels.jl
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data = dat)
```

`bf()` keeps the same shape in both: the first formula's left-hand side is the
response and its `μ` predictor; each later `param ~ …` formula sets that
distributional parameter (`sigma` defaults to `~ 1`).

## Families

| drmTMB (R) | DRModels.jl (Julia) | extra parameters |
|---|---|---|
| `gaussian()` | `Gaussian()` | `sigma` |
| `student()` | `Student()` | `sigma`, `nu` |
| `skew_normal()` | `SkewNormal()` | `sigma`, `nu` (slant `alpha`; moment form on both sides) |
| `poisson()` | `Poisson()` | — (mean only); `zi` on both sides; `hu` is refused on both sides (#726; the hurdle Poisson is the next row) |
| `truncated_poisson()` | `TruncatedPoisson()` | — (mean only); add `hu` for the hurdle Poisson model on both sides |
| `nbinom2()` | `NegBinomial2()` | `sigma` (dispersion `θ = 1/σ²`); `zi` on both sides; Julia also accepts `hu` here (the R hurdle is the next row) |
| `truncated_nbinom2()` | `TruncatedNegBinomial2()` | `sigma` (dispersion `θ = 1/σ²`); add `hu` for the hurdle NB2 model on both sides |
| `beta_family()` | `Beta()` | `sigma` (precision `φ = 1/σ²`) |
| `beta_binomial()` | `BetaBinomial()` | `sigma` (`φ = 1/σ²`) |
| `binomial()` | `Binomial()` | — (mean only) |
| `Gamma()` | `Gamma()` | `sigma` (CV; shape `α = 1/σ²`) |
| `lognormal()` | `LogNormal()` | `sigma` |
| `zero_one_beta()` | `ZeroOneBeta()` | `sigma`, `zoi`, `coi` |
| `tweedie()` | `Tweedie()` | `sigma` (`φ`), `nu` (power `p`) |
| `cumulative_logit()` | `CumulativeLogit()` | — (ordered cutpoints) |
| `biv_gaussian()` | `Gaussian()` + `bf(mu1=…, mu2=…, rho12=…)` | `sigma1`, `sigma2`, `rho12` |

## Formula grammar

| Intent | drmTMB (R) | DRModels.jl (Julia) |
|---|---|---|
| Mean + scale | `bf(y ~ x, sigma ~ x)` | `bf(@formula(y ~ x), @formula(sigma ~ x))` |
| Extra parameter | `bf(y ~ x, sigma ~ 1, nu ~ 1)` | `bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1))` |
| Random intercept | `y ~ x + (1 \| g)` | `@formula(y ~ x + (1 \| g))` |
| Random slope | `y ~ x + (1 + x \| g)` | `@formula(y ~ x + (1 + x \| g))` |
| Crossed REs | `y ~ x + (1 \| g) + (1 \| h)` | `@formula(y ~ x + (1 \| g) + (1 \| h))` |
| Two-column response | `cbind(s, f) ~ x` | `@formula(cbind(s, f) ~ x)` |
| Zero-inflation | `bf(y ~ x, zi ~ 1)` | `bf(@formula(y ~ x), @formula(zi ~ 1))` |
| Hurdle (NB2) | `bf(y ~ x, sigma ~ 1, hu ~ 1)` with `truncated_nbinom2()` | `bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(hu ~ 1))` with `TruncatedNegBinomial2()` or `NegBinomial2()` |

### Bivariate (two responses + residual correlation)

```r
# R — drmTMB
drmTMB(bf(mu1 = y1 ~ x, mu2 = y2 ~ x, sigma1 = ~ x, sigma2 = ~ 1, rho12 = ~ 1),
       family = biv_gaussian(), data = dat)
```

```julia
# Julia — DRModels.jl  (ρ12 is the residual correlation, on atanh ρ12)
fit = drm(
    bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
       sigma1 = @formula(sigma1 ~ x), sigma2 = @formula(sigma2 ~ 1),
       rho12 = @formula(rho12 ~ 1)),
    Gaussian(); data = dat)
```

### Structured effects & meta-analysis

| Intent | drmTMB (R) | DRModels.jl (Julia) |
|---|---|---|
| Relatedness matrix | `y ~ x + relmat(1 \| id)`, `K = K` | `@formula(y ~ x + relmat(1 \| id))`, `K = K` |
| Animal model | `y ~ x + animal(1 \| id)`, `A = A` | `@formula(y ~ x + animal(1 \| id))`, `A = A` |
| Phylogenetic | `y ~ x + phylo(1 \| species)`, `tree = tree` | `@formula(y ~ x + phylo(1 \| species))`, `tree = tree` |
| Spatial | `y ~ x + spatial(1 \| site)`, `coords = xy` (range fixed at the median pairwise distance) | `@formula(y ~ x + spatial(1 \| site))`, `coords = xy` (range fixed at the median pairwise distance, as drmTMB, on every route) |
| Meta-analysis (univariate) | `gaussian()` + `meta_V(v)` | `Gaussian()` + `meta_V(v)` |
| Meta-analysis (bivariate, known sampling covariance) | `meta_V(V = meta_vcov_bivariate(...))` **inside** `mu1` | `meta_vcov_bivariate(...)` passed as `drm(...; V = V)` — see [meta-analysis](model-guides/meta-analysis.md) |

## Post-fit accessors

For the Gaussian model in [The fit call](#The-fit-call), read the
residual standard-deviation coefficients with `fixef(fit, dpar = "sigma")`
in R and `fixef(fit, :sigma)` in Julia. The Julia call is not in the 0.9.0
release; see the end of
[Fitted means for a Gamma animal model](#Fitted-means-for-a-Gamma-animal-model).
R returns a named coefficient vector. Julia returns a named tuple with `names` and `estimate`.
These coefficients are on the log residual standard-deviation scale.

| drmTMB (R) | DRModels.jl (Julia) |
|---|---|
| `coef(fit)` / `fixef(fit)` | `coef(fit)` / `fixef(fit)` |
| `lapply(coef(fit), names)` (a list by distributional parameter) | `coefnames(fit)` (one flat vector; names repeat across blocks) |
| `vcov(fit)` | `vcov(fit)` |
| `confint(fit, method = "wald")` | `confint(fit; method = :wald)` |
| `confint(fit, method = "profile")` / `profile(fit)` | `confint(fit; method = :profile)` |
| parametric bootstrap CIs | `bootstrap_ci(bf(...), Family(); data, B = 300)` |
| `logLik(fit)` | `loglik(fit)` |
| `AIC(fit)` / `BIC(fit)` | `aic(fit)` / `bic(fit)` |
| `nobs(fit)` | `nobs(fit)` |
| `deviance(fit)` | `deviance(fit)` |
| `df.residual(fit)` | `dof_residual(fit)` |
| `ranef(fit)` | `ranef(fit)` |
| random-effect SDs | `re_sd(fit)` / `vc(fit)` |
| `sigma(fit)` | `sigma(fit)` |
| `rho12(fit)` | `rho12(fit)` |
| `corpairs(fit)` | `corpairs(fit)` / `corpairs_data(fit)` |
| `fitted(fit)` / `residuals(fit)` | `fitted(fit)` / `residuals(fit)` |
| `predict(fit, newdata)` (response scale, random effects at zero) | `predict(fit, newdata; type = :response)` |
| `predict(fit)` (the fitted rows, random effects at their fitted modes) | `predict(fit)` |
| predict **every** distributional parameter at new data | `predict_parameters(fit, newdata; type = :response)` |
| predict **every** distributional parameter for the fitted rows (random effects at their fitted modes) | `predict_parameters(fit)` |
| in-sample fitted per-observation parameters | `marginal_parameters(fit)` |
| build a covariate grid for prediction | `prediction_grid(reference; predictor = values, …)` |
| `simulate(fit)` (fresh random effects, `re.form = NA`) | `simulate(fit; data)` (fresh random effects, `re = :marginal`; `re = :zero` sets them to zero; random-effect fits need `data`, except temporal fits can simulate their full marginal chain without it) |
| `summary(fit)` | `summary(fit)` (prints the Wald coefficient table) |
| `weights(fit)` | `weights(fit)`: the prior weights from `drm(...; weights = w)`, or `nothing` (fixed-effect ML routes, Gaussian or Poisson with one `(1 | g)` (Poisson also with `zi`), Gaussian `meta_V`, the residual bivariate Gaussian, Student-t and lognormal, and the bivariate Gaussian with the same `(1 | p | g)` on both means, ML and REML; other routes refuse `weights =`) |
| `drm_control(maxit =, start =, multi_start =, se =)` | `control = DRMControl(maxit =, start =, multi_start =, se =)`; `maxit` / `start` / `multi_start` on fixed-effect routes and on one mean random intercept `(1 | g)` (Gaussian, Poisson, NegBinomial2, Gamma, Beta, LogNormal, Student, Binomial; other mixed models refuse them, #1219), `se = false` on every route (`control_info(fit)` reports what it did) |
| `obj$gr(opt$par)` / `sdreport()$cov.fixed` | `gradient(fit)` / `hessian(fit)` (negative log-likelihood, `coef(fit)` order and scale) |
| `family(fit)` | `family(fit)` |
| `is_converged(fit)` / convergence diagnostics | `is_converged(fit)` / `check_drm(fit)` |
| `convergence_status(fit)` (`"converged"` / `"not_converged"` / `"boundary"` / `"degenerate"`) | `convergence_status(fit)` (`:converged` / `:not_converged` / `:boundary` / `:degenerate`) |
| `convergence_info(fit)` | `convergence_info(fit)` (same field names; `max_gradient` is the Newton step in standard errors in both) |

### Prediction

drmTMB centres prediction on `predict(fit, newdata)`, which returns the
response-scale prediction with any random effects set to zero (an average
group). DRModels.jl's `predict` also sets them to zero, so for the GLM-type
families (Gaussian, Poisson, NegBinomial2, Gamma, Beta, Binomial) the two
predictions compare directly; it adds first-class verbs for the *other*
distributional parameters:

| Intent | drmTMB (R) | DRModels.jl (Julia) |
|---|---|---|
| Response-scale prediction at new data (random effects at zero) | `predict(fit, newdata)` | `predict(fit, newdata; type = :response)` |
| Linear-predictor (link) scale | `predict(fit, newdata, type = "link")` | `predict(fit, newdata; type = :link)` |
| Predict **all** distributional parameters | (capability: predict each `bf()` parameter) | `predict_parameters(fit, newdata; type = :response)` |
| In-sample fitted per-obs parameters | (capability: per-observation fitted parameters) | `marginal_parameters(fit)` |
| Build a covariate grid | (capability: hold-others / sweep grid) | `prediction_grid(reference; predictor = values, …)` |

- `predict(fit, newdata; type = :response)` returns `invlink(Xβ̂)` with
  random effects set to 0 (for the GLM-type families, `exp`/`logistic`/identity
  applied to `Xβ̂`; for ZeroOneBeta, `logistic(Xβ̂)`, the Beta-component mean
  rather than the mixture mean; for `LogNormal`, the log-scale `μ`, as in
  drmTMB); `type = :link` returns `Xβ̂`; `type = :mean` returns `E[Y]` at the new
  rows (drmTMB's `type = "mean"`), and `type = :median` is the LogNormal
  `exp(Xβ̂)`. Univariate
  gives a vector; bivariate gives `Dict(:mu1 => …, :mu2 => …)`. With a
  nonlinear link this is the prediction for an average group, not the mean
  averaged over groups.
- `predict_parameters(fit, newdata)` returns a
  `Dict(:mu => …, :sigma => …, …)` with one entry per distributional parameter
  the family carries (plus any of `:nu`, `:zi`, `:hu`, `:zoi`, `:coi`); a
  bivariate fit returns `:mu1, :mu2, :sigma1, :sigma2, :rho12`. `type = :response`
  (default) applies each parameter's inverse link (σ via `exp`, ρ12 via `tanh`);
  `type = :link` returns each working-scale linear predictor.
- `marginal_parameters(fit)` reads the stored in-sample fitted parameters
  straight from the fit (no recomputation); in-sample it equals
  `predict_parameters(fit, data)` on the response scale for the mean and `sigma`
  of the GLM-type families (the `predict_parameters` docstring lists the
  exceptions).
- `prediction_grid(reference; predictor = values, …)` builds a `newdata` column
  table by sweeping the named predictors over their value ranges (their Cartesian
  product) while holding every other predictor at its reference (mean for numeric
  columns). It is pure data, so it composes directly:
  `predict_parameters(fit, prediction_grid(...))`.
- **Fitted values agree by default, with one caveat.** drmTMB's `fitted(fit)` adds the fitted
  random-effect modes to each fitted row and returns the rows used in the fit.
  DRModels.jl's `fitted(fit)` does the same: the default is `re = :conditional`,
  and a fit with a missing response returns the used rows only. The values agree
  with drmTMB's to 1e-6 or better on the Gaussian, LogNormal and phylo routes. On the routes
  that integrate the random intercept by adaptive quadrature (the default for one
  `(1 | g)` on Poisson, NegBinomial2, Binomial, BetaBinomial, Gamma, Beta, Tweedie and
  CumulativeLogit) they differ by about 1e-4 to 5e-3 on the cells checked (Student agreed
  to 1e-9 on its one cell, where the group SD is at the boundary). Here the fitted modes come from the more
  accurate integration (adaptive quadrature), while drmTMB maximises a Laplace
  approximation, so the two packages stop at slightly different parameters. The
  drmTMB `fitted()` is the Laplace value, not an error on either side. A fit made with
  `marginal = :Laplace` on one ordinary `(1 | g)` of Poisson, NegBinomial2, Binomial, Gamma
  or Beta keeps the inner-mode solve at the fitted parameters, so `fitted(fit)` is conditional
  there and agrees with drmTMB's to 1e-6 on the cells checked (the Laplace fit is the same
  objective as drmTMB's). The same holds for a Binomial `(1 + x | g)` block with a
  `:probit` or `:cloglog` link and for a `ZeroOneBeta` `(1 | g)` (here the modes move
  only the Beta component of the mixture mean). Pass
  `fitted(fit; re = :zero)` for the population-level value with every random
  effect at zero, which is what `predict(fit, newdata)` returns on the GLM-type
  routes (and what `fitted(fit)` returned before the default changed). The
  single `relmat(1 | g)`, `animal(1 | g)` and dense `phylo(1 | g)` Gaussian fits and the
  `phylo(1 | g)` Laplace fits of Poisson, Binomial, BetaBinomial, NB2, Gamma and Beta
  keep their modes, so `fitted(fit)` is conditional there. So do the zero-inflated
  Poisson, zero-inflated NB2 and zero-truncated NB2 fits with one `(1 | g)` and the
  `CumulativeLogit` fit with `(1 | g) + (0 + x | g)`: `fitted(fit)` is
  `(1 - zi) * mu`, `mu / (1 - P(0))` or the expected category score, with the modes
  in `mu` or in the linear predictor, as drmTMB's `fitted()`. So do a BetaBinomial fit with an
  `sd(g)` formula on its mean random effect, and a `marginal = :VA` fit, whose modes are the
  means of the fitted normal approximations. The Gamma
  `animal(1 + x | g)` fit with `sigma ~ 1` and one `sd()` formula each for the intercept
  and the slope keeps them as well (see
  [Fitted means for a Gamma animal model](#Fitted-means-for-a-Gamma-animal-model)).
  A Gamma `animal(1 | g)` fit without an `sd()` formula does not, so `fitted(fit)`
  refuses there unless you pass `re = :zero`. A route that does not keep
  the modes needed for the conditional value (for example a `relmat` or `animal` count
  fit, `ZeroOneBeta` with a structured random effect, bivariate fits with random effects,
  a random effect on `sigma` when the mean depends on `sigma` (except the `LogNormal`
  `sigma ~ ... + (1 | g)` fit, which keeps its `sigma` modes), the crossed
  adaptive-quadrature opt-in routes) refuses the
  default with a message that names `re = :zero`; it never returns population
  values under the conditional default. `residuals(fit)` is `y - fitted(fit)`
  and takes the same `re` keyword. `residuals(fit; type = :quantile)` defaults to
  a **marginal** PIT (random intercept integrated out); drmTMB's
  `residuals(type = "quantile")` is **conditional** on fitted modes ([#1101](https://github.com/itchyshin/DRModels.jl/issues/1101),
  decisions 25 Oct and 17 Nov 2026). In Julia, `quantile_reference = :plugin` matches drmTMB
  where modes exist. `sigma(fit)` also returns the used rows only, so `fitted`, `residuals` and
  `sigma` all have length `nobs(fit)`, and so does `simulate(fit)` (#1352: rows
  dropped for a missing response are not simulated). drmTMB has a second missing-data policy that returns full-length
  values with `NA` for the unused rows; DRModels.jl matches the default (drop)
  policy only, and the second one is a planned follow-up.
  For LogNormal and zero-inflated, hurdle or
  truncated counts both packages return the unconditional response mean `E[Y]` (`exp(μ + σ²/2)`, `(1 - π) μ`,
  `μ / (1 - P(0))`, `(1 - π) μ / (1 - P(0))`), and `predict(fit, newdata; type =
  :mean)` is the same quantity at new rows. A bivariate `LogNormal` fit follows the
  same rule per response (`Dict(:mu1 => …, :mu2 => …)`; drmTMB returns an `n × 2`
  matrix), and its `predict(type = :response)` is the log-scale location.
  `fit.means[:mu]` keeps the component mean.
- For the residual-only bivariate Gaussian example, both packages drop
  partly observed pairs by default. Set
  `missing = miss_control(response = "include")` to retain their measured
  responses and use the corresponding marginal likelihood.
- For unweighted fixed-effect bivariate Lognormal and Student-t fits,
  use `missing = miss_control(response = "include")` with the original
  data in both R and Julia. A complete pair contributes the joint
  density. When one response is missing, the measured response
  contributes its marginal density. Use complete predictors and at
  least one complete pair to estimate the residual correlation.
  To fit complete pairs only, select the same rows in both packages.

  ```julia
  keep = .!ismissing.(data.y1) .& .!ismissing.(data.y2)
  complete_data = map(column -> column[keep], data)
  ```

  Use `complete_data` with the bivariate formula. The same filtering
  in R makes the likelihood and named parameter blocks comparable for
  the unweighted fixed-effect examples.
- Residuals from these two families have a different shape in each route.
  In DRModels.jl, `residuals(fit)` is a `Dict` with the keys `:mu1` and `:mu2`,
  and a cell with no measured response is `NaN`. In drmTMB, the native R engine returns a
  two-column matrix, and `engine = "julia"` returns a list of two numeric
  vectors named `mu1` and `mu2` (pick them by name; their order can differ
  between Julia versions). `residuals(fit; type = :pearson)` and
  `residuals(fit; type = :quantile)` are not available for `LogNormal()` or
  `Student()` with a bivariate response, and both throw an `ArgumentError`.
  drmTMB refuses them too, in every route.

With a compatible DRModels.jl backend, drmTMB's `engine = "julia"`
can retain one-sided observations in unweighted fixed-effect
bivariate Lognormal and Student-t models. Set
`missing = miss_control(response = "include")` and supply the original
data. The fitted model reports the number of rows with at least one measured
response on this Julia-backed route. Older Julia backends may require
complete pairs for Lognormal on this bridge route.

drmTMB's exact R spelling for per-parameter prediction is not asserted here.
The response-scale `predict` calls name the intended comparable operation; parity
is established only for the specific outputs and fixtures listed in the
[parity evidence](drmtmb-parity.md), not for every family or prediction type.

### Fitted means for a Gamma animal model

Simulate 16 observations on each of 32 animals. The model uses
separate SD regressions for the intercept and slope, with group-level
predictors `z0` and `z1`. The rows and columns of the relationship
matrix `A` follow the animal labels in `ids`. Run this R block first,
then run Julia from the same working directory.

```r
library(drmTMB)
set.seed(20261030L)
n_group <- 32L
n_each <- 16L
ids <- sprintf("animal_%02d", seq_len(n_group))
A <- 0.45^abs(outer(seq_len(n_group), seq_len(n_group), "-"))
dimnames(A) <- list(ids, ids)
z0_group <- rep(c(-1, 1), each = n_group / 2L)
z1_group <- rep(c(-1, 1), times = n_group / 2L)
alpha0 <- c(`(Intercept)` = log(0.38), z0 = 0.35)
alpha1 <- c(`(Intercept)` = log(0.30), z1 = -0.4)
L <- t(chol(A))
u0 <- drop(L %*% stats::rnorm(n_group))
u1 <- drop(L %*% stats::rnorm(n_group))
b0 <- exp(alpha0[[1L]] + alpha0[[2L]] * z0_group) * u0
b1 <- exp(alpha1[[1L]] + alpha1[[2L]] * z1_group) * u1
animal_index <- rep(seq_len(n_group), each = n_each)
x <- rep(seq(-1.2, 1.2, length.out = n_each), times = n_group)
mu <- exp(0.25 + 0.2 * x + b0[animal_index] + x * b1[animal_index])
sigma <- 0.4
shape <- sigma^-2
data <- data.frame(
  y = stats::rgamma(length(mu), shape = shape, rate = shape / mu),
  x = x,
  id = factor(ids[animal_index], levels = ids),
  z0 = z0_group[animal_index],
  z1 = z1_group[animal_index]
)

write.csv(data, "gamma-training.csv", row.names = FALSE)
write.table(A, "gamma-relationship.csv", sep = ",",
            row.names = FALSE, col.names = FALSE)
writeLines(ids, "gamma-ids.txt")
fit_r <- drmTMB(
  bf(y ~ x + animal(1 + x | id, A = A), sigma ~ 1,
     sd(id, level = "animal", dpar = "mu", coef = "(Intercept)") ~ z0,
     sd(id, level = "animal", dpar = "mu", coef = "x") ~ z1),
  family = Gamma(link = "log"), data = data, engine = "tmb"
)
```

In Julia, load the same responses, relationship matrix and labels.

```julia
using DRModels, DelimitedFiles

rows, _ = readdlm("gamma-training.csv", ','; header=true)
data = (; y=Float64.(rows[:, 1]), x=Float64.(rows[:, 2]),
        id=String.(rows[:, 3]), z0=Float64.(rows[:, 4]), z1=Float64.(rows[:, 5]))
A = readdlm("gamma-relationship.csv", ',', Float64)
ids = readlines("gamma-ids.txt")
fit_j = drm(
    bf(@formula(y ~ x + animal(1 + x | id)), @formula(sigma ~ 1),
       @formula(sd(id, animal, coef(intercept)) ~ z0),
       @formula(sd(id, animal, coef(x)) ~ z1)),
    Gamma(); data, A, ids,
)
@assert is_converged(fit_j)
```

Keep the default `se = true` here. With `se = false`, Julia skips the
curvature check, so `is_converged(fit_j)` returns `false` even for the
same estimates.

Compare the same prediction target across packages.

| Target | Native drmTMB | Native DRModels.jl |
| --- | --- | --- |
| Conditional fitted means | `fitted(fit_r)` | `fitted(fit_j)` |
| Fitted means with animal effects set to zero | `predict(fit_r, data, type = "response")` | `fitted(fit_j; re = :zero)` |

The conditional fitted means include the estimated animal effects.
On this one simulated dataset of 512 observations, the two packages
agreed to about `1e-7` or better for both targets. Other datasets,
machines or package versions may give different gaps.

`residuals(fit_j)` uses the conditional fitted means. The default
`residuals(fit_j; type = :quantile)` does not: for this model it still
judges each response against the Gamma distribution at the zero-effect
mean. Use `residuals(fit_j; type = :quantile, quantile_reference = :plugin)`
for quantile residuals at the conditional fitted means.

`fitted(fit_j)` for this model and `fixef(fit, :sigma)` are not in
the DRModels.jl 0.9.0 release. They come with
[pull request 1844](https://github.com/itchyshin/DRModels.jl/pull/1844) in this repository.
No release number has been assigned to them yet, and a development build that
has them may still report its version as 0.9.0. Until that pull request is
released, a Julia session with 0.9.0 will stop at those two calls.

## Deliberate difference — the log-scale numerical guard

Both twins guard the `log(sigma)` linear predictor inside the likelihood so a
runaway scale cannot blow the objective up, and **both report the guarded value**:
`sigma(fit)`, `simulate` and the quantile residuals describe the scale the
likelihood actually scored, not a raw `exp(X_sigma * beta_sigma)` the model never
evaluated (drmTMB `drm_clamped_sigma_eta()`; DRModels.jl `_reported_sigma`).

The *bands* differ on purpose. drmTMB soft-clamps every scale family at
`logsigma_clamp = c(-12, 12, 3)`. DRModels.jl keeps each family's own band — NB2
±20, Gamma ±15, Beta ±15 (margin 3) — because those families carry
`size`/`shape`/`precision` `= exp(-2 * eta_sigma)`, where drmTMB's ±12 would
distort legitimate fits (a near-Poisson NB2 wants `eta_sigma` ≈ -15); and the
**Gaussian fixed-effects core is not clamped at all**, since its objective is
well behaved without one. So on a row where `|eta_sigma| > 12` the two twins'
likelihoods, optima and reported scales can differ — a documented divergence,
not a bug. A fit that reaches any of these bands is at a dispersion boundary:
the objective is flat there, the Wald SEs are untrustworthy, and the reported
scale is honest about what was scored rather than a reliable estimate.

## Deliberate difference — the intercept–slope correlation range

For an ordinary correlated intercept and slope, such as `(1 + x | g)`, drmTMB
bounds the correlation by `|rho| <= 0.99999999`. DRModels.jl estimates the
covariance through a Cholesky factor with a positive diagonal, which admits any
`|rho| < 1`, and keeps that wider range. The two twins can score different
likelihoods, and report different optima, only when the correlation lies beyond
drmTMB's bound, which is a fit on the boundary of the covariance matrix.

## Naming rules to remember

- **Scale is `sigma`, never `tau`.** `bf(y ~ x, tau ~ x)` is rejected — use
  `sigma`. (Group-level phylo/spatial/study variances are reported as named
  covariance summaries, not as a residual scale.)
- **`rho12` is the bivariate *residual* correlation** between the two responses
  (on the `atanh` scale). It is only valid in the keyword `bf(mu1 = …, mu2 = …,
  rho12 = …)` form — not as a univariate parameter.
- **ML is the default.** REML is an option (the likelihoods are not comparable
  across different fixed-effect structures, so ML is used for model selection).

For the optional R-to-Julia route, see [Coming from R](coming-from-r.md).
It is limited to the documented admitted models; ordinary `drmTMB` use
continues to use the default R engine.

## GLM quick parity

These calls fit the same model in both packages and return the same numbers. They were
checked on 25 December 2026 with **drmTMB 0.9.0 (`5adfdaf9b`)** and **DRModels.jl `ba1fceb85`**,
using the native R engine and Julia's default ML fits. The paired examples use identical
observations `d`, prediction rows `nd`, and treatment contrasts for `f` (levels `a`, `b`,
`c`, with `a` as the reference).

| Model or operation | drmTMB (R) | DRModels.jl (Julia) |
| --- | --- | --- |
| Gaussian, identity | `drmTMB(bf(y ~ x + f), family = gaussian(), data = d)` | `drm(bf(@formula(y ~ x + f)), Gaussian(); data = d)` |
| Bernoulli, logit | `drmTMB(bf(y_bin ~ x + f), family = binomial(), data = d)` | `drm(bf(@formula(y_bin ~ x + f)), Binomial(); data = d)` |
| Grouped binomial, logit | `drmTMB(bf(cbind(k, n - k) ~ x + f), family = binomial(), data = d)` | `drm(bf(@formula(cbind(k, n - k) ~ x + f)), Binomial(); data = d)` |
| Poisson, log | `drmTMB(bf(y_cnt ~ x + f), family = poisson(), data = d)` | `drm(bf(@formula(y_cnt ~ x + f)), Poisson(); data = d)` |
| Known offset | `drmTMB(bf(y_cnt ~ x + f + offset(off)), family = poisson(), data = d)` | `drm(bf(@formula(y_cnt ~ x + f + offset(off))), Poisson(); data = d)` |
| Prior weights | `drmTMB(bf(y_cnt ~ x + f), family = poisson(), data = d, weights = w)` | `drm(bf(@formula(y_cnt ~ x + f)), Poisson(); data = d, weights = w)` |
| Incomplete model rows | `drmTMB(bf(y ~ x + f), family = gaussian(), data = d_na)` | `drm(bf(@formula(y ~ x + f)), Gaussian(); data = d_na)` |
| Fitted log-likelihood | `as.numeric(logLik(fit))` | `loglik(fit)` |
| Coefficients | `coef(fit)` | `coef(fit)` |
| Wald standard errors | `summary(fit)` | `stderror(fit)` |
| Linear predictor | `predict(fit, nd, type = "link")` | `predict(fit, nd; type = :link)` |
| Response mean | `predict(fit, nd, type = "response")` | `predict(fit, nd; type = :response)` |

- **Trials:** both packages accept `cbind(k, n - k)`. The two arguments are successes
  and failures, not successes and totals. The response prediction is a probability, not
  `n` times that probability. With `n = 1` this is the Bernoulli likelihood. Both refuse
  a proportion with the number of trials in `weights`.
- **Links:** for linear predictor `eta`, the response is `eta` (Gaussian),
  `1 / (1 + exp(-eta))` (both binomial forms), or `exp(eta)` (Poisson).
- **Offsets and weights:** supply `off` in the prediction data too; both packages stop
  without it. Adding a constant to the training and prediction offsets shifts the fitted
  intercept by its negative without changing predictions. A Poisson prior weight of two
  per observation gives the same likelihood and coefficients as duplicating rows.
- **Missing data:** both packages drop a row with a missing response or predictor.
  Julia prints a warning with the number of rows dropped.
- **Inference:** Gaussian ML estimates the residual variance using the number of
  observations, not the residual degrees of freedom, so its standard errors are smaller
  than those of R's `lm()`.

Three things differ:

| What | drmTMB (R) | DRModels.jl (Julia) | Effect |
| --- | --- | --- | --- |
| Predictor that is an *ordered* factor | Polynomial contrasts (`f.L`, `f.Q`), R's default for ordered factors | Treatment contrasts, as for any other factor | Same likelihood and predictions, different coefficients. To compare them, use `factor(f, ordered = FALSE)` in R. |
| Level order of a *text* predictor, and so its reference level | The sorting rules of the computer's language setting. In English, `apple`, `Banana`, `cherry`: the reference is `apple`. | Character codes: capital letters come before small ones, and accented letters after both. `Banana`, `apple`, `cherry`: the reference is `Banana`. | Same likelihood and predictions, but the coefficients can differ in value and sign. It matters when the labels mix capital and small letters or have accents. Set the order yourself, as shown below. |
| Coefficient names | `fb`, `x:fb` | `f: b`, `x & f: b` | Labels only |

To give a text predictor the same reference level in both languages, state the level order.
The first level is the reference:

```r
dat$f <- factor(dat$f, levels = c("apple", "Banana", "cherry"))
```

```julia
using CategoricalArrays: categorical
dat = merge(dat, (; f = categorical(dat.f; levels = ["apple", "Banana", "cherry"])))   # dat is a named tuple
```

### Worked example: the same data in both languages

Plant height with a numeric and a three-level predictor. In R:

```r
library(drmTMB)
plants <- data.frame(
  height = c(3, 5, 2, 8, 6, 9, 4, 11, 7, 12, 10, 21),
  light  = c(0.2, 0.9, 0.1, 1.4, 0.3, 1.1, 0.0, 1.6, 0.2, 0.8, 0.5, 1.7),
  site   = rep(c("a", "b", "c"), each = 4)
)
fit <- drmTMB(bf(height ~ light + site), family = gaussian(), data = plants)
summary(fit)$coefficients
logLik(fit)
new_plants <- data.frame(light = c(0.5, 1), site = c("b", "c"))
predict(fit, new_plants)
```

```text
                   estimate std_error
mu:(Intercept)    0.7137500 0.8305651
mu:light          5.8250000 0.6963820
mu:siteb          2.4175000 0.9872919
mu:sitec          7.1262500 0.9903571
sigma:(Intercept) 0.3312903 0.2041241
'log Lik.' -21.00275 (df=5)
[1]  6.04375 13.66500
```

In Julia:

```@example glm
using DRModels
plants = (;
    height = [3, 5, 2, 8, 6, 9, 4, 11, 7, 12, 10, 21],
    light = [0.2, 0.9, 0.1, 1.4, 0.3, 1.1, 0.0, 1.6, 0.2, 0.8, 0.5, 1.7],
    site = repeat(["a", "b", "c"], inner = 4),
)
fit_plants = drm(bf(@formula(height ~ light + site)), Gaussian(); data = plants)
new_plants = (; light = [0.5, 1.0], site = ["b", "c"])
(; estimate = coef(fit_plants), std_error = stderror(fit_plants), loglik = loglik(fit_plants),
   response = predict(fit_plants, new_plants))
```

The last estimate is `log(sigma)`, the log of the residual SD. The tutorials have the
same pair for [Poisson counts with an offset](tutorials/count-nbinom2.md) and for
[successes out of trials](tutorials/proportion-beta-binomial.md).

### How this was checked

`test/test_glm_api_parity_1829.jl` compares the Julia calls of the first table with
closed-form likelihoods and information matrices on a fixed 180-row design, checks the
Julia side of the three differences above, and compares the Julia code of the three
worked examples with the R output printed beside it.
`test/glm_api_parity_1829.R` compares the native R fits of the same design with
`stats::glm`, checks the R side of the three differences, and runs the R code of the worked
examples again to confirm the output printed here. The test suite does not run the R
file; from a checkout of DRModels.jl, with drmTMB installed:

```sh
Rscript test/glm_api_parity_1829.R
```
