# Handling missing data

!!! note "Status — Partial"
    Related drmTMB article: [Handling missing data](https://itchyshin.github.io/drmTMB/articles/missing-data.html).
    drmTMB's missing-data routes are much broader than DRModels.jl's today.
    DRModels.jl drops rows with a missing response by default.
    `drm_listwise` drops incomplete rows explicitly. The experimental
    `mi()` route handles one or two missing predictors for a Gaussian
    response. Some bivariate fits can retain the measured half of a pair.

Real data sets have gaps. What DRModels.jl does with them depends on whether
the gap is in the **response** (the variable on the left of `~`) or in a
**predictor** (a variable on the right).

## Missing responses

If some response values are `missing` (or `NaN`), `drm` fits the rows whose
response is observed and warns how many rows it dropped. This is the same
default as glmmTMB's `na.action`. Dropping these rows gives unbiased estimates
when missingness depends only on the predictors in the model, not on the
unobserved response value itself.

```@example missing
using DRModels, Random
Random.seed!(3)

n = 60
x = randn(n)
y = 1 .+ 0.5 .* x .+ 0.4 .* randn(n)
y_obs = Union{Missing,Float64}[i % 10 == 0 ? missing : y[i] for i in 1:n]   # 6 gaps

fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian();
          data = (; y = y_obs, x))
coef(fit, :mu)
```

For a univariate Gaussian model, `missing = miss_control(response = "include")`
says that these gaps are expected. The estimates are the same and there is no
warning, but a `missing` predictor is then an error instead of a dropped row.
`miss_control(response = "drop")` is the default behaviour.

For a bivariate model, the default drops a row when either response
is missing.

For unweighted fixed-effect bivariate Lognormal and Student-t fits,
use `missing = miss_control(response = "include")` with the original
data in both R and Julia. A complete pair contributes the joint
density. When one response is missing, the measured response
contributes its marginal density. Use complete predictors and at
least one complete pair to estimate the residual correlation.
In Julia, `residuals(fit; type = :response)` returns observed minus fitted
responses in the `:mu1` and `:mu2` entries. Missing cells remain `NaN`.
For Lognormal fits, the subtraction uses the original response units.
The [R and Julia guide](../rosetta.md) also shows a complete-pair filter.

## Missing predictors

A `missing` predictor value makes `drm` drop that row and warn how many rows it
dropped and which columns caused it (R's `na.omit`, as drmTMB does; #1089).
`nobs(fit)` counts the rows used, and prior `weights` are dropped with their
rows. A `NaN` predictor is not dropped: it is an input error. A `relmat`,
`animal` or `spatial` model whose levels the drop would reorder is refused by
name, because its matrix is matched to the levels by position.

**Missing grouping labels** are handled differently from drmTMB: a `missing`,
`NaN` or `Inf` in a random-effect grouping column makes `drm` stop with an
`ArgumentError` (#1112), while drmTMB drops those rows. Drop the rows first with
`drm_listwise(formula, data)` when you want drmTMB-compatible complete cases.

You have two choices for missing predictors.

**Complete-case analysis.** Either let `drm` drop the rows, as above, or do it
yourself first. [`drm_listwise`](@ref) removes every row with a missing or
non-finite value in any column the model uses, warns how many rows it dropped
and which columns caused it, and returns data ready for `drm`. Use it when you
want the drop to be explicit, when predictors contain `NaN` or `Inf`, or when
you need the complete-case data for `bootstrap_ci`. The example turns the
warning off and reports the row counts instead:

```@example missing
z = randn(n)
z_obs = Union{Missing,Float64}[i % 7 == 0 ? missing : z[i] for i in 1:n]
dat = (; y, x, z = z_obs)

form  = bf(@formula(y ~ x + z), @formula(sigma ~ 1))
clean = drm_listwise(form, dat; verbose = false)   # verbose = true (default) warns
(rows_before = n, rows_after = length(clean.y))
```

```@example missing
fit_cc = drm(form, Gaussian(); data = clean)
coef(fit_cc, :mu)
```

Complete-case analysis is unbiased when the rows are missing completely at
random, and it wastes the observed values in the dropped rows.

**Model the missing predictor (experimental).** For a Gaussian response,
writing `mi(x)` in the mean formula and giving a model for `x` integrates the
missing `x` values out of the likelihood instead of dropping their rows. This
supports one Gaussian or binary predictor, or two independent Gaussian
predictors, with fixed effects only. See
[Modelled missing predictors](@ref joint-predictor-formula) for the syntax,
a worked example, and the full list of limits.

## What is not available yet

- multiple imputation, or an `na.action`-style option to choose the
  behaviour;
- full-information likelihood that keeps the observed half of an incomplete
  bivariate pair;
- missing-predictor models for non-Gaussian responses, for count, ordinal or
  proportion predictors, or together with random or structured effects (drmTMB
  supports several of these);
- missing-predictor models through the R bridge beyond the narrow route above.

If you need one of these, fit the model in drmTMB, or impute outside the
package and analyse each imputed data set separately.

## See also

- [What is tested](../capabilities.md), section "Absent / out-of-scope"
- [Checking and using fitted models](model-workflow.md)
