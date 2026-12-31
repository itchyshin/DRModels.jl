# Model fitting and post-fit tools

!!! note "Status: Reference"
    Mirrors drmTMB's [Model fitting and post-fit tools](https://itchyshin.github.io/drmTMB/reference/index.html) (23 in drmTMB). The fitting verb is [`drm`](@ref); the post-fit accessors below cover coefficients, fitted scale / correlation, random-effect estimates, predictions, simulation, inference, and convergence diagnostics.

## Fitting

```@docs
drm
DrmFit
```

## Optimization controls

`DRMControl` selects fitting controls; `control_info` reports what the fit used.
The returned `DRMControlReport` is an Experimental interface, as defined in
[API stability](../api-stability.md).

```@docs
DRMControl
control_info
DRMControlReport
```

`gradient(fit)` and `hessian(fit)` return the gradient and Hessian of the negative
log-likelihood the optimiser minimised, in `coef(fit)` order (see
[Convergence](../model-guides/convergence.md)).

```@docs
gradient
hessian
```

## Fixed-effect priors

Priors are built with `drm_priors` and passed to `drm`; `resolve_priors` shows how
each prior maps onto a coefficient before fitting. See [Fixed-effect priors](../priors.md)
for worked examples.

```@docs
AbstractDrmPrior
drm_priors
drm_prior_normal
drm_prior_ridge
drm_prior_sd_gamma
resolve_priors
drm_resolve_priors
```

## Coefficients and (co)variance

```@docs
fixef
re_sd
vc
coeftable
coef
coefnames
vcov
nobs
```

## Fitted scale and correlation

```@docs
sigma
corpairs
rho12
coevolution_cor
coevolution_vc
coevolution_summary
```

## Random-effect estimates

```@docs
ranef
```

## Prediction and simulation

```@docs
predict
predict_parameters
marginal_parameters
prediction_grid
fitted_distribution
FittedDistribution
exceedance
ExceedanceVector
simulate
fitted
residuals
```

### Predicting distributional parameters

!!! warning "Prediction interpretation"
    `predict_parameters` sets random and structured effects to zero; it does not
    integrate over their fitted distributions. With a nonlinear link, these are
    different predictions: for example, `exp(η)` differs from averaging
    `exp(η + b)` over a non-degenerate random effect `b`. Interpret the result as
    a fixed-effect prediction.

[`predict`](@ref) with `type = :response` returns `invlink(Xβ)` for the
mean or location parameter, with random and structured effects set to zero.
Its interpretation depends on the family: LogNormal returns a response-scale
median; truncated Poisson and NB2 return the untruncated base rate or mean,
rather than the expected positive count. ZeroOneBeta returns the interior
beta-component mean, and CumulativeLogit returns the location predictor rather
than an expected category score. A distributional regression also models scale
and, for bivariate responses, correlation. Use
[`predict_parameters`](@ref) to obtain the population-level value of **every**
distributional parameter the model carries (`:mu`, `:sigma`, plus any family
extras) at new covariate values, also with random / structured effects set to
zero. These values apply each parameter's inverse link to its fixed-effect
linear predictor; they do not integrate over the random-effect distribution.
[`marginal_parameters`](@ref) is the cheap in-sample accessor that reads the
fitted per-observation parameters straight off the fit. [`prediction_grid`](@ref)
builds the new-data table to sweep over (varying chosen predictors, holding the
rest at a reference value).

```julia
using DRModels, Random
Random.seed!(20260603)

x = randn(500)
y = 0.5 .- 0.8 .* x .+ exp.(-0.3 .+ 0.4 .* x) .* randn(500)
data = (; y, x)

# Gaussian location–scale fit: both μ and σ depend on x.
fit = drm(bf(@formula(y ~ 1 + x), @formula(sigma ~ 1 + x)), Gaussian(); data = data)

# Per-distributional-parameter prediction over a covariate sweep.
grid = prediction_grid((; x = data.x), x = range(-2, 2; length = 11))
p = predict_parameters(fit, grid)   # Dict(:mu => …, :sigma => …) on the response scale
p[:mu]                              # predicted mean across the sweep
p[:sigma]                          # predicted scale across the sweep

# Working (link) scale instead: returns Xβ̂ per parameter.
predict_parameters(fit, grid; type = :link)[:mu]

# In-sample fitted parameters, straight off the fit (no recomputation).
marginal_parameters(fit)            # == predict_parameters(fit, data) in-sample
```

## Formula-fitted finite-state missing predictors

!!! warning "Experimental"
    Exported for evaluation, not yet stable. API and numerics may
    change. The R bridge accepts the bounded inputs shown in the
    [joint missing-predictor guide](model-specification.md#joint-predictor-formula).

For one ordinal or categorical missing predictor in the bounded Gaussian joint
route, construct the predictor model with `impute_model`; use
`CategoricalLogit()` for nominal states. `JointFiniteDrmFit` retains the raw
kernel coefficients and covariance. For ordinal predictors, `cutpoints(fit)`
provides the constrained cutpoints separately. [Modelled missing predictors](model-specification.md#joint-predictor-formula)
shows the public formula route, predictions, and current limits.

```@docs
DRModels.CategoricalLogit
DRModels.JointFiniteDrmFit
DRModels.cutpoints
```

### Prepared-model fitting

The low-level Experimental `fit_prepared_joint` overloads accept
`PreparedJointModel`, `PreparedFiniteJointModel`, and
`PreparedTwoJointGaussianModel`. Each uses
`initial = prepared_joint_initial(model)` and `g_tol = 1e-8` by default.
The initial vector must have the model's parameter length and finite entries;
`g_tol` must be finite and positive. These overloads use L-BFGS with forward
automatic differentiation. They return `PreparedJointFit`,
`PreparedFiniteJointFit`, and `PreparedTwoJointGaussianFit`, respectively,
with convergence and covariance status retained in their metadata.
See the [`fit_prepared_joint`](@ref)
for the lower-level interface; these overloads do not expand the formula or
R-bridge admission boundaries above.

```@docs
DRModels.PreparedJointModel
DRModels.PreparedJointFit
DRModels.PreparedFiniteJointModel
DRModels.PreparedFiniteJointFit
DRModels.prepared_joint_model
DRModels.prepared_joint_rowloglik
DRModels.prepared_joint_conditional_moments
DRModels.fit_prepared_joint
```

### [Prepared negative log-likelihood](@id prepared_joint_nll)

`prepared_joint_nll(model, theta)` returns
`-sum(prepared_joint_rowloglik(model, theta))` for the prepared Gaussian,
finite-state, and two-Gaussian-predictor routes. It evaluates the supplied
parameter vector without fitting the model. Predictor-only rows retain their
predictor likelihood; rows with the response and all modelled predictors missing
contribute zero. These are Experimental array interfaces with the same
admission and uncertainty limits described above.

### Prepared-model summaries and finite-state imputations

`joint_missing_summary(fit)` returns a NamedTuple whose fields depend on the
prepared route. Finite-state fits return `predictor`, `variable`, `levels`,
`original_row`, `observed_y`, `observed_x`, `conditional_probabilities`,
`conditional_mean`, `conditional_variance`, `conditional_status`, `all_rows`,
`predictor_only_rows`, `uncertainty_status`, `optimizer_status`, and
`covariance_status`. A `JointFiniteDrmFit` forwards to this same summary.
Two-predictor Gaussian fits return `predictor_variables`, `original_row`,
`observed_y`, `observed_x` (a pair of masks), `conditional_mean`,
`conditional_covariance`, `conditional_status`, `all_rows`,
`predictor_only_rows`, `uncertainty_status`, `optimizer_status`, and
`covariance_status`. Returned arrays are copies of the retained metadata.

For a missing finite-state predictor, `imputed(fit)` reports an ordinal
conditional expected score or a categorical modal state index in `estimate`.
The states are numbered `1:length(levels)`; `levels` supplies their labels.
The `source` column distinguishes `conditional_expected_score` from
`conditional_modal_category`. With `se = true` and usable retained covariance,
an ordinal `std_error` is the conditional state-score SD; it does not include
parameter-estimation uncertainty. Categorical `std_error` is unavailable.
Check `uncertainty_status`, and use the summary's `conditional_probabilities`
for state probabilities. Observed rows keep their observed state index when
`rows = :all`; the default `rows = :missing` selects missing predictor rows.

## Inference

Check the status as well as the bounds of a profile interval. A signed infinite
bound can mean that no crossing was found within the searched range, or that an
endpoint solve failed. `profile_result` distinguishes these outcomes in `stats`
and `failed`; `confint` warns about failed endpoint solves.

For coupled non-Gaussian location–scale fits, `endpoint_diagnostics` also records
why each endpoint search stopped, its last evaluated candidate and its residual.
A candidate from a failed search is diagnostic information, not a confidence
limit. Through the experimental R bridge (`engine = "julia"`), inspect
`conf.status` and `profile.message` in the returned interval table. A failed result must not be read as evidence of
an unbounded interval.

```@docs
confint
stderror
profile_result
bootstrap_ci
bootstrap_summary
bootstrap_result
```

### Experimental calibrated likelihood

How much of the variance do observations in the same group share?
Here four groups have four records each. The kernel is one for observations
in the same group and zero otherwise. The estimated repeatability is
about 0.146. At a repeatability of one, all independent variance disappears.
The covariance becomes singular, so that candidate is unavailable.

```julia
using DRModels
n = 16
X = ones(n, 1)
K = [Float64(cld(i, 4) == cld(j, 4)) for i in 1:n, j in 1:n]
y = [2.0, 2.5, 1.8, 2.1, 2.1, 1.6, 2.2, 2.0,
     2.7, 2.2, 2.4, 1.9, 1.8, 2.0, 1.6, 2.1]
fit = calibrated_confset(y, X, K; target=:repeatability,
    grid=collect(0.0:0.1:1.0), level=0.95, nsim=99, seed=7)
(fit.estimate, fit.status, last(fit.tests).fit_status)
```

The small simulation budget illustrates the interface. Inspect the
candidate table in `fit.tests` before interpreting any retained values.
Use a finer grid and more draws near a change in the decision. These
matrix functions leave the default interval methods unchanged.

```@docs
calibrated_confset
calibrated_correlation_set
```

## Information criteria

```@docs
loglik
loglikelihood
ml_loglik
reml_loglik
estimation_method
reml_objective_at
dof
aic
bic
aicc
```

## Model comparison

```@docs
lrtest
anova
weights
update
```

## Diagnostics and accessors

```@docs
check_drm
bridge_diagnostics
family
convergence_status
convergence_info
is_converged
converged
deviance
dof_residual
r2_constant_sigma
objective_at
drm_provenance
```

## Fit summaries and route inventories

```@docs
Base.summary(::DrmFit)
niterations
profile_targets
structured_effects
```

## Derived phylogenetic quantities and boundary comparisons

```@docs
gaussian_locscale_phylo_sds
profile_sigma_a
bootstrap_sigma_a
repeatability
lrt_boundary
```

## R bridge and preprocessing

These entries document the Julia-side interface used by the optional R bridge.
[Coming from R](../coming-from-r.md) explains the optional route and
refusals; these docstrings do not expand that contract.

```@docs
drm_bridge
drm_bridge_inference
drm_bridge_objective_at
drm_listwise
```

## Staged pair association diagnostics

```@docs
PairAssociation
integration_diagnostics
```

## Phylogenetic penalty (MAP)

[`drm_phylo_penalty`](@ref) is the Julia twin of drmTMB's `drm_phylo_penalty()`:
pass `penalty = drm_phylo_penalty(...)` to [`drm`](@ref) to turn a phylogenetic
variance-component fit into a **MAP** estimate. [`drm_phylo_penalty_sweep`](@ref)
refits across a grid of correlation-penalty scales so you can see whether a
conclusion moves with the prior. [`PhyloCorPenaltyNeedsTwoSD`](@ref) is the
typed refusal when `cor_sd` is asked of a model that has no phylogenetic
correlation to penalize.

```@docs
drm_phylo_penalty
drm_phylo_penalty_sweep
PhyloPenalty
PhyloCorPenaltyNeedsTwoSD
```

## Staged pair association

[`associate_pairs`](@ref) estimates a latent-normal association between two
already-fitted univariate models (drmTMB's staged, frozen-margin route). The
kernel must be given explicitly as [`latent_normal`](@ref); [`association`](@ref)
is the post-fit summary.

```@docs
associate_pairs
biv_associate
latent_normal
association
```

## Heritability, ICC, and derived quantities

```@docs
heritability
icc
bias_correct
```

## Boundary inference

```@docs
chibar_pvalue
```

## Cross-family post-fit

Accessors for a cross-family `drm(...)` result. The cross-family bivariate route is
**experimental** and not ready for routine use: narrow documented evidence, no interval
coverage, and the dependence it reports is a latent-scale scalar correlation
(`fit.rho_latent`), not a `rho12` formula. [`mf_coef`](@ref) is the tidy
coefficient table; the other `mf_*` helpers live beside it in the module.

```@docs
rho_latent
```

## Engine constructors (q=4 and coevolution)

`AugProblem`, `make_problem`, and `fit_q4_sparse_tmb` are low-level exported
interfaces behind the q=4 PLSM path. Use `drm(...)` for ordinary model fitting;
these bindings serve scripts that prepare engine inputs directly.

### [AugProblem](@id AugProblem)

`AugProblem` holds the augmented-phylogeny data and q=4 design matrices used
by the sparse engine.

### [make_problem](@id make_problem)

`make_problem(phy, y1, y2, X1, X2, Xs1, Xs2, Xr; species = 1:phy.n_leaves)`
builds that problem and its root-conditioned precision from a phylogeny.

### [fit_q4_sparse_tmb](@id fit_q4_sparse_tmb)

`fit_q4_sparse_tmb(prob, Q_cond; θ0 = ..., ...)` runs sparse q=4 optimisation.
Starting values must be supplied as either `θ0` (the full parameter vector)
or `β0` (the mean coefficients).

`fit_q4_sparse_tmb`, `fit_q4_sparse_fisherz`, `fit_coevolution` and
`fit_coevolution_q2_residual` return a `NamedTuple`. Its `converged` is the raw optimiser
flag; its `status` applies the rules of [`convergence_status`](@ref), so
`fit.status === :converged` means what `is_converged(fit)` means for a `drm` fit. The
check needs a finite-difference Hessian; `check_status = false` skips it.

The documented q=4 marginal evaluator and general-q coevolution bindings are
listed below.

```@docs
marginal_nll
CoevoProblem
lc_to_cov
```

```@docs
DRModels.joint_missing_summary
```
