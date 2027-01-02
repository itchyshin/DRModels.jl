# gaussian_core.jl — public formula front end + univariate Gaussian
# location–scale fitter (fixed effects, maximum likelihood). The drmTMB homepage
# model: a formula for the mean μ and a formula for the (log) scale σ.
#
# Public-verb decision (resolves issue #18): the Julia fit verb is `drm(...)`;
# the formula bundle is `bf(...)` (alias `drm_formula(...)`), mirroring
# brms / drmTMB. Each formula's left-hand side names its distributional
# parameter — `y ~ …` sets the response + μ predictor, `sigma ~ …` sets log σ.

using StatsModels: @formula, FormulaTerm, Term, ConstantTerm, FunctionTerm,
    schema, apply_schema, modelcols
using Statistics: std, mean
using Random: default_rng
import StatsAPI: coef, coefnames, vcov, nobs, fitted, residuals, predict, aic, bic, dof, deviance, dof_residual, StatisticalModel, loglikelihood
import Tables

"""
    Gaussian()

Gaussian response family: identity link on the mean `μ`, log link on the scale
`σ` (so `σ` coefficients act on `log σ`). Mirrors `drmTMB::gaussian()`.

```julia
# Growth curves: a correlated random intercept + slope on the mean AND a random
# intercept on sigma, same grouping factor (#960; per-group 3-D Laplace, as drmTMB):
fit = drm(bf(@formula(weight ~ 1 + time + diet + (1 + time | chick)),
             @formula(sigma ~ 1 + time + diet + (1 | chick))), Gaussian(); data = dat)
vc(fit)[:chick]               # 2×2 intercept/slope covariance
exp(coef(fit, :resd)[1])      # SD of the sigma random intercept
```
"""
struct Gaussian end

"""
    DrmFormula

A bundle of one linear-predictor formula per distributional parameter, built by
[`bf`](@ref). `response` is the response column; `forms` is ordered
`:mu => rhs, :sigma => rhs, …`.
"""
struct DrmFormula
    response::Symbol
    forms::Vector{Pair{Symbol,Any}}
    response2::Any   # failures in `cbind(s, f)`: a column (`Symbol`) or arithmetic on columns (`Expr`); else nothing
    # Populated at fit time (`drm(f::DrmFormula, ...)`, gaussian_core.jl) with the
    # `StatsModels.schema(...)` object built from the TRAINING data, one entry per
    # distributional parameter (`:mu`, `:sigma`, …). `predict` / `predict_parameters`
    # reuse it so a factor predictor's contrasts/level order/reference level come
    # from the fitted data, not from whatever rows `newdata` happens to contain
    # (issue #609 item 1: subset, reordered, or unseen levels in `newdata`).
    schema_cache::Base.RefValue{Dict{Symbol,Any}}
    # Stable metadata for ordinary random-effect SD targets. The corresponding
    # form key is private and unique, so same-group coefficients cannot alias.
    sd_targets::Dict{Symbol,NamedTuple}
end

DrmFormula(response::Symbol, forms::Vector{Pair{Symbol,Any}}, response2) =
    DrmFormula(response, forms, response2, Ref(Dict{Symbol,Any}()),
               Dict{Symbol,NamedTuple}())

DrmFormula(response::Symbol, forms::Vector{Pair{Symbol,Any}}, response2,
           sd_targets::Dict{Symbol,NamedTuple}) =
    DrmFormula(response, forms, response2, Ref(Dict{Symbol,Any}()), sd_targets)

DrmFormula(response::Symbol, forms::Vector{Pair{Symbol,Any}}, response2,
           schema_cache::Base.RefValue{Dict{Symbol,Any}}) =
    DrmFormula(response, forms, response2, schema_cache, Dict{Symbol,NamedTuple}())

# 2-arg convenience: single-column response (the common case).
DrmFormula(response::Symbol, forms::Vector{Pair{Symbol,Any}}) = DrmFormula(response, forms, nothing)

# Distributional parameters the univariate front end accepts as a *secondary*
# formula LHS. The mean μ comes from the response formula, so it is not listed
# here; the two-response parameters live in the keyword form. Whether a given
# family actually uses a parameter (e.g. Gaussian has no `nu`) is a separate,
# family-level question handled in `drm`.
const _UNIVARIATE_DPARS = (:sigma, :nu, :zi, :hu, :zoi, :coi)

# Parameters valid only through the bivariate keyword form
# `bf(mu1 = …, mu2 = …, sigma1 = …, sigma2 = …, rho12 = …)`.
const _BIVARIATE_DPARS = (:mu1, :mu2, :sigma1, :sigma2, :rho12)

# Validate one secondary formula's parameter name, mirroring the reserved syntax
# drmTMB rejects (with parallel intent). `seen` accumulates accepted names so a
# parameter given twice is caught as a duplicate.
function _check_dpar_name!(seen::Set{Symbol}, name::Symbol)
    if name === :mu
        throw(ArgumentError("bf: the mean μ is set by the response formula (the first " *
            "argument) — pass the μ predictor there, not a separate `mu ~ …`."))
    elseif name === :tau
        throw(ArgumentError("bf: the scale parameter is named `sigma`, never `tau` — " *
            "write `sigma ~ …`."))
    elseif name in _BIVARIATE_DPARS
        throw(ArgumentError("bf: `$name` is a bivariate (two-response) parameter; use the " *
            "keyword form `bf(mu1 = …, mu2 = …, sigma1 = …, sigma2 = …, rho12 = …)`."))
    elseif !(name in _UNIVARIATE_DPARS)
        throw(ArgumentError("bf: unknown distributional parameter `$name`. Valid secondary " *
            "parameters are " * join(_UNIVARIATE_DPARS, ", ") * "."))
    elseif name in seen
        throw(ArgumentError("bf: duplicate formula for `$name` — give one formula per " *
            "distributional parameter."))
    end
    push!(seen, name)
    return name
end

"""
    bf(response_formula, dpar_formulas...)
    drm_formula(response_formula, dpar_formulas...)

Bundle one formula per distributional parameter, exactly as drmTMB. The first
formula `y ~ …` sets the response and the `μ` predictor; each later formula
`param ~ …` (e.g. `sigma ~ …`) sets that parameter's predictor. `sigma` defaults
to `~ 1` when omitted.

The secondary parameter on each formula's left-hand side must be one of
`$(join(_UNIVARIATE_DPARS, ", "))`. Mirroring drmTMB, `bf` rejects reserved /
mis-typed syntax with a clear error: `tau` (the scale is `sigma`), `mu` as a
separate formula (μ comes from the response), the two-response parameters
`mu1/mu2/sigma1/sigma2/rho12` in this positional form (use the keyword form),
unknown parameter names, and a parameter given more than once.

For successes out of trials the response is `cbind(successes, failures)`. The
failures may be a column or `+`, `-`, `*`, `/` arithmetic on columns, as in
`cbind(y, trials - y) ~ …`.
"""
function bf(mu::FormulaTerm, dpars::FormulaTerm...)
    lhs = mu.lhs
    if lhs isa FunctionTerm && lhs.f === cbind        # cbind(successes, failures) ~ …
        response, response2 = _cbind_response_columns(lhs)
    elseif lhs isa FunctionTerm && lhs.f === (/) && length(lhs.args) == 2
        # drmTMB-style `y / trials ~ x` parses as a FunctionTerm; reading `.sym` leaked
        # "type FunctionTerm has no field sym" (#1538, same failure class as #1336).
        throw(ArgumentError("bf: the response `$(lhs.exorig) ~ …` uses a proportion spelling " *
            "(`successes / trials`) that is not supported. For Binomial() trial counts use " *
            "`cbind(successes, failures) ~ …` or `cbind(y, trials - y) ~ …` instead."))
    elseif lhs isa FunctionTerm
        throw(ArgumentError("bf: the response must be a plain column or `cbind(successes, failures)`; " *
            "got `$(lhs.exorig)`."))
    else
        response = lhs.sym; response2 = nothing
    end
    forms = Pair{Symbol,Any}[:mu => mu.rhs]
    sd_targets = Dict{Symbol,NamedTuple}()
    seen = Set{Symbol}()
    for f in dpars
        flhs = f.lhs
        # Location–scale–scale (#544): `sd(g) ~ …` puts a linear predictor on the
        # log SD of the `(1 | g)` random effect (drmTMB grammar). Stored under a
        # prefixed key so the family routers can extract or refuse it explicitly.
        if flhs isa FunctionTerm && (flhs.f === sd || flhs.f === sd_phylo)
            marker = flhs.f === sd ? "sd" : "sd_phylo"
            (1 <= length(flhs.args) <= 3 && flhs.args[1] isa Term) ||
                throw(ArgumentError("bf: `$marker()` takes the grouping variable of the random " *
                    "effect, an optional dependence level, and an optional `coef(term)` selector, e.g. " *
                    "`sd(g) ~ x`, `sd(g, coef(x)) ~ z`, or `sd(g, animal, coef(x)) ~ z`."))
            grpsym = flhs.args[1].sym
            member = nothing
            target_level = :iid
            target_dpar = :mu
            extras = flhs.args[2:end]
            selectors = filter(a -> a isa FunctionTerm && a.f === coef, extras)
            dpars = filter(a -> a isa Term && a.sym in (:mu, :sigma), extras)
            levels = filter(a -> a isa Term && !(a in dpars), extras)
            length(selectors) <= 1 && length(levels) <= 1 &&
                length(dpars) <= 1 &&
                length(selectors) + length(levels) + length(dpars) == length(extras) ||
                throw(ArgumentError("bf: `$marker($grpsym, …)` accepts at most one distributional parameter, one dependence level, and one `coef(term)` selector."))
            !isempty(dpars) && (target_dpar = only(dpars).sym)
            if !isempty(selectors)
                selector = only(selectors)
                length(selector.args) == 1 && selector.args[1] isa Term ||
                    throw(ArgumentError("bf: `coef()` in `sd($grpsym, …)` takes one simple random-effect coefficient term."))
                member = selector.args[1].sym
            end
            if !isempty(levels)
                lvl = only(levels).sym
                lvl in (:phylogenetic, :phylogenetic_interaction, :spatial, :animal, :relmat) ||
                    throw(ArgumentError("bf: `sd($grpsym, $lvl)` — the dependence level must be " *
                        "one of phylogenetic, phylogenetic_interaction, spatial, animal, relmat."))
                target_level = lvl
            end
            # Canonical grammar mirrors drmTMB: `sd(group)` for the iid (1 | g)
            # random effect, `sd(group, phylogenetic)` or
            # `sd(group, phylogenetic_interaction)` for a structured SD
            # (drmTMB: `sd(group, level = "phylogenetic")`; @formula does not
            # parse keyword arguments or string literals, so the level is a bare
            # symbol here). `sd_phylo(group)` is the DEPRECATED legacy spelling,
            # kept working like the twin keeps it, and canonicalised identically.
            is_phylo = if flhs.f === sd_phylo
                length(flhs.args) == 1 ||
                    throw(ArgumentError("bf: `sd_phylo()` already names the phylogenetic level — " *
                        "use `sd($grpsym, phylogenetic) ~ …` for the canonical spelling."))
                Base.depwarn("`sd_phylo(g) ~ …` is deprecated; use `sd(g, phylogenetic) ~ …` " *
                             "(drmTMB: `sd(g, level = \"phylogenetic\")`).", :sd_phylo)
                true
            else
                # `sd(g, phylogenetic, coef(term)) ~ …` is a coefficient-specific
                # target (phylo(1 + x | g) q2 routes); the intercept-only legacy
                # `sdphy_` key is kept for the selector-free spelling.
                target_level === :phylogenetic && member === nothing
            end
            is_phylo && member !== nothing && throw(ArgumentError(
                "bf: `coef()` selectors are not supported with the deprecated `sd_phylo()` spelling; " *
                "use `sd(g, phylogenetic, coef(term)) ~ …`."))
            is_phylo && target_dpar !== :mu && flhs.f === sd_phylo && throw(ArgumentError(
                "bf: distributional-parameter selectors for structured SD targets are not implemented."))
            # `sd(g, phylogenetic, sigma) ~ z` (drmTMB `sd(g, level = "phylogenetic",
            # dpar = "sigma")`): a sigma-side phylogenetic SD target. It is stored as a
            # generic sd target (level :phylogenetic, dpar :sigma), not as the mean-side
            # `sdphy_` key, and is routed to the Gaussian sigma-SD Laplace engine.
            is_phylo && target_dpar === :sigma && (is_phylo = false)
            key = if is_phylo
                Symbol("sdphy_", grpsym)
            else
                Symbol("__sd_target_", length(sd_targets) + 1)
            end
            any(p -> first(p) === key, forms) &&
                throw(ArgumentError("bf: duplicate `$marker($grpsym) ~ …` formula."))
            is_phylo || any(t -> t.group === grpsym && t.level === target_level &&
                                 t.member === member && t.dpar === target_dpar,
                            values(sd_targets)) &&
                throw(ArgumentError("bf: duplicate `$marker($grpsym) ~ …` formula for the same random-effect target."))
            push!(forms, key => f.rhs)
            is_phylo || (sd_targets[key] = (
                group = grpsym, level = target_level, member = member,
                dpar = target_dpar, block = nothing,
            ))
            continue
        end
        flhs isa Term || throw(ArgumentError("bf: each distributional-parameter formula " *
            "must read `param ~ …` with a parameter name on the left (got `$(f.lhs)`)."))
        name = _check_dpar_name!(seen, flhs.sym)
        push!(forms, name => f.rhs)
    end
    any(p -> first(p) === :sigma, forms) || push!(forms, :sigma => ConstantTerm(1))
    _temporal_check_forms(forms, (:mu,))
    _i_mark_forms!(forms)                         # `I(expr)` terms (i_term.jl)
    return DrmFormula(response, forms, response2, sd_targets)
end
const drm_formula = bf

"""
    DrmFit

A fitted distributional regression model. Accessors: [`coef`](@ref),
`coef(fit, :mu)`, [`vcov`](@ref), [`loglik`](@ref), [`nobs`](@ref),
[`fixef`](@ref).
"""
struct DrmFit{F}
    family::F
    blocks::Vector{Pair{Symbol,UnitRange{Int}}}
    coefnames::Vector{Pair{Symbol,Vector{String}}}
    theta::Vector{Float64}
    vcov::Matrix{Float64}
    loglik::Float64
    nobs::Int
    converged::Bool
    means::Dict{Symbol,Vector{Float64}}   # fitted mean per mean-parameter
    obs::Dict{Symbol,Vector{Float64}}      # observed response per mean-parameter
    scales::Dict{Symbol,Vector{Float64}}   # residual scale(s) for simulation
    formula::Any                           # the DrmFormula / BivariateDrmFormula (for predict)
    nll::Any                               # objective θ ↦ nll(θ) (for profile intervals)
    nllgrad::Any                           # optional gradient callback (g, θ) -> g
    ranef::Any                             # per-group conditional RE estimates (BLUPs); nothing if no RE
    estim_method::Symbol                   # :ML (default), :REML, or :MAP (penalized) — the estimator used
    reml_loglik::Float64                   # REML log-likelihood (NaN unless estim_method == :REML)
    ml_loglik::Float64                     # ML log-likelihood (always set; for cross-structure comparison)
    marginal::Symbol                       # :LA (default), :Laplace, :VA (ELBO; #136) or :AGHQ
    phylo_penalty::Float64                 # penalty at the optimum (NaN unless estim_method == :MAP)
    penalty::Any                           # the PhyloPenalty spec that produced it; nothing for ML/REML
    iterations::Int                        # optimiser iterations actually taken; -1 = not recorded
    # The tip matrix a `phylo(1 | g)` field's SD is defined against. Every phylo
    # mean fit maps rows to tips by name (`_phylo_mean_leaf_index`, #482); the
    # routes differ only in scale. `:covariance` (the default): the raw
    # branch-length covariance `sigma_phy_dense` (the sparse phylo-mean route on a
    # NON-ultrametric tree, meta_V and non-Gaussian Laplace routes). `:correlation`:
    # `_phylo_correlation`, the tip correlation (the dense Gaussian structured
    # fallback, the two-structured route, and the sparse phylo-mean route on an
    # ultrametric tree, which is fitted at unit height, #979). The bootstrap
    # simulator reads it so its draws come from the model that was fitted.
    phylo_scale::Symbol
    # What `drm(...; control, weights)` did (#942 #948 #994 #931): a
    # `DRMControlReport`, or `nothing` when neither keyword was given. Set only by
    # the `drm` entry wrapper (`_withcontrolinfo`, src/control.jl), after the route
    # has returned, so the `_with*` rebuilders below need not carry it.
    control_info::Any
    # `:ok` (the default), or `:skipped` when the caller turned standard errors off
    # (`se = false`, `q4_vcov = false`), or `:boundary_all` when the Hessian guard
    # flagged every coordinate (set by the `drm` entry, `_reconcile_guard_flags`).
    # `vcov` is all-NaN in a skipped, a failed and an all-flagged covariance, so this
    # is the only record of which one happened. The
    # twin `convergence_status` does not apply its covariance steps to a skipped
    # one, as drmTMB does for `drm_control(se = FALSE)` (FX3b). Set by
    # `_withuncertainty`.
    uncertainty::Symbol
    # `:ok` (the default), `:count_mle_nonexistent` when the Poisson / NB2
    # fixed-effect cone screen found no finite MLE (#1109), or
    # `:binomial_separation` when the fixed-effect binomial screen found
    # (quasi-)complete separation (#1186), `:ordinal_separation` when the
    # fixed-effect cumulative-logit screen did (#1221), `:betabinomial_separation` when
    # the fixed-effect beta-binomial screen did (#1220), or `:power_at_bound` when the crossed
    # Tweedie power ended at an end of its search interval. This is the twin
    # `convergence_status` geometry step (FX3b). It is kept apart from `vcov` so
    # the verdict is the same whether or not standard errors were computed. Set
    # by `_withgeometry`.
    geometry::Symbol
    # `true` when the fit failed: the objective ended on its failure marker or was not
    # finite, or the log-likelihood ran away (>= 1e15 in magnitude) without convergence
    # (`_loglik_is_failed`). Every reader asks this flag, not the size of `loglik` (#1769).
    failed::Bool

    # Inner constructor: `converged` is the optimiser flag AND a finite,
    # non-sentinel optimum. A non-finite log-likelihood, a failed-fit sentinel
    # (`-1e18`, `-floatmax`), or a non-finite coefficient
    # never lands as `converged = true` (#1009, #1012, #1019).
    # `failed` is worked out here; a caller can only add to it.
    function DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged,
                    means, obs, scales, formula, nll, nllgrad, ranef, estim_method,
                    reml_loglik, ml_loglik, marginal, phylo_penalty, penalty,
                    iterations, phylo_scale, control_info, uncertainty, geometry,
                    failed::Bool = false)
        # `new` does not convert. The previous default constructor did, and
        # fitters pass the odd Int log-likelihood or adjoint covariance.
        new{typeof(family)}(
            family,
            convert(Vector{Pair{Symbol,UnitRange{Int}}}, blocks),
            convert(Vector{Pair{Symbol,Vector{String}}}, coefnames),
            convert(Vector{Float64}, theta),
            convert(Matrix{Float64}, vcov),
            convert(Float64, loglik),
            convert(Int, nobs),
            !failed && _report_converged(converged, loglik, theta),
            convert(Dict{Symbol,Vector{Float64}}, means),
            convert(Dict{Symbol,Vector{Float64}}, obs),
            convert(Dict{Symbol,Vector{Float64}}, scales),
            formula, nll, nllgrad, ranef, estim_method,
            convert(Float64, reml_loglik),
            convert(Float64, ml_loglik),
            marginal,
            convert(Float64, phylo_penalty),
            penalty,
            convert(Int, iterations),
            phylo_scale,
            control_info, uncertainty, geometry,
            failed || _loglik_is_failed(loglik, converged))
    end
end

# 11-arg outer constructor: formula + nll + nllgrad + ranef default to nothing;
# estim_method defaults to :ML and reml/ml loglik to NaN / the supplied loglik
# (the fitters use this; drm() attaches the formula via _withformula, the
# objective via _withnll, the BLUPs via _withranef, and REML metadata via _withreml).
# `marginal` defaults to `:LA` (the route's default integrator: GHQ-32 on an
# ordinary `(1 | g)` and on Gaussian `sigma ~ 1 + (1 | g)`, Laplace on most other
# random-effect structures); `_withmarginal` tags a `:VA`, `:AGHQ` or `:Laplace` fit.
DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged, means, obs, scales) =
    DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged, means, obs, scales,
           nothing, nothing, nothing, nothing, :ML, NaN, loglik, :LA)

# 19-arg compatibility constructor: the penalized-MAP slots default to "absent".
# Every pre-existing fitter builds a fit with 11 or 19 positional arguments, so
# adding `phylo_penalty` / `penalty` to the struct must not force ~70 call sites
# across 20 family files to change. `_withmap` is the only way to set them.
DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged, means, obs, scales,
       formula, nll, nllgrad, ranef, estim_method, reml_loglik, ml_loglik, marginal) =
    DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged, means, obs, scales,
           formula, nll, nllgrad, ranef, estim_method, reml_loglik, ml_loglik, marginal, NaN, nothing, -1,
           :covariance)

# 22-arg compatibility constructor: `phylo_scale` defaults to `:covariance`; only
# the routes that fit a phylo field against the tip correlation set it
# (`_withphyloscale`).
DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged, means, obs, scales,
       formula, nll, nllgrad, ranef, estim_method, reml_loglik, ml_loglik, marginal,
       phylo_penalty, penalty, iterations) =
    DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged, means, obs, scales,
           formula, nll, nllgrad, ranef, estim_method, reml_loglik, ml_loglik, marginal,
           phylo_penalty, penalty, iterations, :covariance)

# 23-arg compatibility constructor: `control_info` defaults to `nothing`
# (no `control` / `weights` given), and `uncertainty` and `geometry` default to
# `:ok`; only a caller that turned standard errors off sets `:skipped`
# (`_withuncertainty`), and only the Poisson / NB2 cone and the binomial, ordinal and beta-binomial separation screens set a geometry
# (`_withgeometry`). Every fitter uses it.
DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged, means, obs, scales,
       formula, nll, nllgrad, ranef, estim_method, reml_loglik, ml_loglik, marginal,
       phylo_penalty, penalty, iterations, phylo_scale) =
    DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged, means, obs, scales,
           formula, nll, nllgrad, ranef, estim_method, reml_loglik, ml_loglik, marginal,
           phylo_penalty, penalty, iterations, phylo_scale, nothing, :ok, :ok)

# 25-arg constructor for the `_with*` rebuilders: they carry `uncertainty` and
# `geometry`, and `control_info` stays `nothing` (only `_withcontrolinfo` sets it).
DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged, means, obs, scales,
       formula, nll, nllgrad, ranef, estim_method, reml_loglik, ml_loglik, marginal,
       phylo_penalty, penalty, iterations, phylo_scale, uncertainty, geometry) =
    DrmFit(family, blocks, coefnames, theta, vcov, loglik, nobs, converged, means, obs, scales,
           formula, nll, nllgrad, ranef, estim_method, reml_loglik, ml_loglik, marginal,
           phylo_penalty, penalty, iterations, phylo_scale, nothing, uncertainty, geometry)

_withformula(fit::DrmFit, f) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, f, fit.nll, fit.nllgrad, fit.ranef,
    fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal, fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale,
    fit.uncertainty, fit.geometry)

# `fit.nll` of an exact Gaussian REML fit is the restricted objective at the mean coefficients in `θ`,
# R(β, φ) = ML nll(β, φ) + ½ log|X'V⁻¹X| - ½ p log 2π (D-342, #1706). It is smallest over β at the GLS
# coefficients, where it equals `-loglik(fit)`. Status, derivatives and profiles all read it.
_reml_fit_nll(nll_reml) =
    _FitObjectiveGradient(nll_reml, (g, θ) -> ForwardDiff.gradient!(g, nll_reml, θ), nll_reml)

# Attach the (negative) log-likelihood closure so profile intervals can re-optimise
# the nuisance parameters at each fixed value. nll(θ) must accept the full θ vector.
_withnll(fit::DrmFit, nll, nllgrad = nothing) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula, nll, nllgrad, fit.ranef,
    fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal, fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale,
    fit.uncertainty, fit.geometry)

# `nll` closures of the Laplace fitters warm-start their inner mode solve from the
# previous call, so two calls at the same theta agree only to about 1e-10 (the
# log-determinant term is not stationary in the mode). `_nll_pinned` returns the
# value already stored as the fit's log-likelihood when called at exactly the
# fitted theta, so `fit.loglik == -fit.nll(fit.theta)` holds exactly. At any other
# theta (and for non-Float64 inputs such as ForwardDiff duals) it is `nll`.
function _nll_pinned(nll, theta_hat::AbstractVector{<:Real}, nll_hat::Real)
    pinned = Float64.(theta_hat)
    value = Float64(nll_hat)
    return function (theta)
        theta isa AbstractVector{Float64} && theta == pinned && return value
        return nll(theta)
    end
end

# Attach per-group conditional random-effect estimates (BLUPs). `re` is a
# Dict{Symbol,...} keyed by grouping factor; see ranef(fit) for the public accessor.
_withranef(fit::DrmFit, re) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, re,
    fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal, fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale,
    fit.uncertainty, fit.geometry)

# Fitted-row random-effect record for `fitted(fit)` (the conditional default). A route that
# keeps the modes of its MEAN random effects stores `scales[:cond_fit_eta_re]`: the per-row
# contribution `Z b̂` on the link scale of the mean (identity for Gaussian, log for
# LogNormal and the count families, logit for Binomial / Beta, the linear predictor of
# the ordinal model), in the fit's own row order. `fitted` adds it to the population
# linear predictor. The `cond_` prefix keeps it out of the bridge dpars and out of
# `simulate(newdata)`. A non-finite value is recorded as `:cond_fit_failed`, so the
# conditional default refuses instead of returning NaN.
const _COND_FIT_KEYS = (:cond_fit_eta_re, :cond_fit_failed, :cond_fit_stored, :cond_fit_sigma)

function _record_cond_fit!(scales::AbstractDict, eta::AbstractVector)
    if all(isfinite, eta)
        scales[:cond_fit_eta_re] = collect(Float64, eta)
    else
        scales[:cond_fit_failed] = [1.0]
    end
    return scales
end

# The clamps a route's likelihood puts on its linear predictors (#1796), kept as
# `scales[:clamp_mu]` / `scales[:clamp_sigma] = [lo, hi, margin]`: `margin = 0` is a hard
# `clamp`, `margin > 0` the `_softclamp` of that margin (the identity inside `[lo, hi]`). `sigma`
# is always recorded where it is clamped. `mu` is recorded only where its band is narrower than
# the +-30 at which `_mean_response` caps the reported mean. No record: no clamp on that route.
# The keys are bookkeeping (`_scales_bookkeeping_key`), not distributional parameters.
const _CLAMP_KEYS = (:clamp_mu, :clamp_sigma)

function _record_clamps!(scales::AbstractDict; mu = nothing, sigma = nothing)
    for (key, band) in zip(_CLAMP_KEYS, (mu, sigma))
        band === nothing && continue
        scales[key] = Float64[band[1], band[2], length(band) > 2 ? band[3] : 0.0]
    end
    return scales
end

# Same record for the per-group adaptive Gauss-Hermite routes (`_aghq_marginal_loglik`):
# one Float64 evaluation of the objective at the fitted θ refreshes `bcache` with each group's
# conditional mode b̂_g (natural scale, tolerance 1e-10), and row i loads `Zre[i, :]`.
function _record_cond_fit_aghq!(scales::AbstractDict, nll, θ̂, bcache::AbstractMatrix{Float64},
                                gidx::AbstractVector{<:Integer}, Zre::AbstractMatrix)
    resets = Threads.Atomic{Int}(0)   # this fit's count only (see `_AGHQ_MODE_RESETS`)
    val = task_local_storage(_AGHQ_RESETS_KEY, resets) do
        nll(θ̂)
    end
    q = size(bcache, 1)
    # A group whose mode was not finite was reset to 0 inside the objective, and an infinite
    # objective means a mode solve failed: either way the modes are not the fitted ones.
    if resets[] > 0 || !(val isa Real && isfinite(val))
        scales[:cond_fit_failed] = [1.0]
        return scales
    end
    return _record_cond_fit!(scales, [sum(Zre[i, d] * bcache[d, gidx[i]] for d in 1:q)
                                      for i in eachindex(gidx)])
end

# Conditional structured-field export for the R bridge (b34). A structured
# `relmat()` / `animal()` / `spatial()` fitter records, at the converged theta,
#   * `scales[:cond_eta_re]`: the per-row link-scale contribution of the field,
#     loading_i * mode[g(i)], in DATA row order, and
#   * `scales[:cond_mode_1]`, `[:cond_mode_2]`, ...: the inner Laplace mode of each
#     field component in first-seen group-index order (the order `_group_index`
#     returns, which is the row order of the K / A / Q matrix the bridge sends).
# DRModels.jl's own `fitted()` reads `:cond_fit_eta_re` (below), not these keys; the bridge payload
# reads these keys (`_bridge_dpars` skips every `cond_*` key).
# Marks the conditional export as failed. `DrmFit.scales` is a
# `Dict{Symbol,Vector{Float64}}`, so the flag must be a vector: assigning a scalar
# throws and discards an otherwise converged fit. Only `haskey(scales, :cond_failed)`
# is read downstream.
_mark_cond_failed!(scales::AbstractDict) = (scales[:cond_failed] = [1.0]; scales)

function _attach_conditional_structured!(scales::AbstractDict, eta_re::AbstractVector,
                                         modes::AbstractVector...)
    # A non-finite mode is recorded as a failed export (`:cond_failed`), so the R
    # bridge can warn instead of silently keeping the population-level value.
    if !all(isfinite, eta_re) || !all(m -> all(isfinite, m), modes)
        _mark_cond_failed!(scales)
        return scales
    end
    scales[:cond_eta_re] = collect(Float64, eta_re)
    for (k, m) in enumerate(modes)
        scales[Symbol("cond_mode_", k)] = collect(Float64, m)
    end
    return scales
end

"""
    structured_conditional(fit) -> NamedTuple or nothing

The conditional structured-field contribution a structured fitter recorded:
`(eta_re, modes)`, where `eta_re` is the per-row link-scale contribution of the
field (data row order) and `modes` holds the inner Laplace mode of each field
component. `nothing` when the route records none.
"""
function structured_conditional(fit::DrmFit)
    haskey(fit.scales, :cond_eta_re) || return nothing
    keys_modes = sort!([k for k in keys(fit.scales) if startswith(String(k), "cond_mode_")];
                       by = String)
    return (eta_re = fit.scales[:cond_eta_re],
            modes = [fit.scales[k] for k in keys_modes])
end

# Mark the fit as REML-estimated, recording both the REML and ML log-likelihoods.
# The public `loglik` slot is set to the REML value (with the documented
# cross-structure caveat); `ml_loglik` stays available for ML-style comparison.
_withreml(fit::DrmFit, reml_ll::Real, ml_ll::Real) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, Float64(reml_ll), fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
    :REML, Float64(reml_ll), Float64(ml_ll), fit.marginal, fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale,
    fit.uncertainty, fit.geometry)

# Mark the fit as penalized-MAP. `loglik` is left as the UNPENALIZED data
# log-likelihood (drmTMB keeps `fit$logLik` unpenalized too) and the penalty at
# the optimum is recorded separately, so `-objective == loglik - phylo_penalty`.
_withmap(fit::DrmFit, pen_value::Real, spec) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
    :MAP, fit.reml_loglik, fit.ml_loglik, fit.marginal, Float64(pen_value), spec, fit.iterations, fit.phylo_scale,
    fit.uncertainty, fit.geometry)

_is_fixed_prior_fit(fit::DrmFit) = fit.penalty isa NamedTuple && haskey(fit.penalty, :kind) && fit.penalty.kind in (:fixed_priors, :sd_priors, :correlation_priors, :mixed_priors)
function _prior_kind_label(fit::DrmFit)
    specs = hasproperty(fit.penalty, :specs) ? fit.penalty.specs : AbstractDrmPrior[]
    has_fixed = any(_is_coefficient_prior, specs)
    has_sd = any(p -> p isa Union{SDGammaPrior,ResidualSDGammaPrior}, specs)
    has_correlation = any(p -> p isa CorrelationLKJPrior, specs)
    count(identity, (has_fixed, has_sd, has_correlation)) > 1 && return "mixed-prior"
    has_correlation && return "correlation-prior"
    has_sd && return "SD-prior"
    return "fixed-prior"
end

function _with_prior_table_input(fit, input)
    Tables.istable(input) || return fit
    fit isa DrmFit || throw(ArgumentError("prior tables are not supported for this fit type"))
    _is_fixed_prior_fit(fit) || throw(ArgumentError("prior table fit did not retain prior metadata"))
    meta = merge(fit.penalty, (input_table=deepcopy(input),))
    DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov, fit.loglik,
        fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula,
        fit.nll, fit.nllgrad, fit.ranef, fit.estim_method, fit.reml_loglik,
        fit.ml_loglik, fit.marginal, fit.phylo_penalty, meta, fit.iterations,
        fit.phylo_scale, fit.control_info, fit.uncertainty, fit.geometry)
end

function _with_fixed_priors(fit::DrmFit, rows, data_nll; preserve_grad=false)
    active = !all(r -> r.kind === :ridge && r.precision == 0, rows)
    specs = AbstractDrmPrior[
        r.kind === :residual_sd_gamma ? ResidualSDGammaPrior(r.mean, r.shape, r.rate) :
        FixedPrior(r.kind, r.dpar, r.coef, nothing, r.mean, r.precision, r.constant, r.df)
        for r in rows]
    fixed_penalty = _fixed_prior_value(rows, fit.theta)
    meta = (kind=:fixed_priors, rows=rows, data_nll=data_nll, specs=specs,
            fixed_penalty=fixed_penalty, log_prior=-fixed_penalty, objective=fit.nll(fit.theta))
    grad! = preserve_grad ? fit.nllgrad : (g, theta) -> (g .= ForwardDiff.gradient(fit.nll, theta))
    DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov, fit.loglik,
        fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula,
        fit.nll, grad!, fit.ranef, active ? :MAP : :ML, fit.reml_loglik,
        fit.ml_loglik, fit.marginal, NaN, meta, fit.iterations, fit.phylo_scale,
        fit.uncertainty, fit.geometry)
end

function _with_sd_priors(fit::DrmFit, rows, sdrow, data_nll, specs)
    meta = (kind=:sd_priors, rows=rows, sd_row=sdrow, data_nll=data_nll,
            specs=copy(specs), fixed_penalty=_fixed_prior_value(rows, fit.theta),
            sd_penalty=_sd_prior_value(sdrow, fit.theta),
            log_prior=-(_fixed_prior_value(rows, fit.theta) + _sd_prior_value(sdrow, fit.theta)),
            objective=fit.nll(fit.theta))
    grad! = (g, theta) -> (g .= ForwardDiff.gradient(fit.nll, theta))
    DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov, fit.loglik,
        fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula,
        fit.nll, grad!, fit.ranef, :MAP, fit.reml_loglik, fit.ml_loglik,
        fit.marginal, fit.phylo_penalty, meta, fit.iterations, fit.phylo_scale,
        fit.uncertainty, fit.geometry)
end

function _with_multi_sd_priors(fit::DrmFit, rows, sdrows, data_nll, specs)
    vals = [_sd_prior_value(r, fit.theta) for r in sdrows]
    meta = (kind=:sd_priors, rows=rows, sd_rows=sdrows, data_nll=data_nll,
            specs=copy(specs), fixed_penalty=_fixed_prior_value(rows, fit.theta),
            sd_penalties=vals, sd_penalty=sum(vals),
            log_prior=-(_fixed_prior_value(rows, fit.theta) + sum(vals)),
            objective=fit.nll(fit.theta))
    DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov, fit.loglik,
        fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula,
        fit.nll, fit.nllgrad, fit.ranef, :MAP, fit.reml_loglik, fit.ml_loglik,
        fit.marginal, fit.phylo_penalty, meta, fit.iterations, fit.phylo_scale,
        fit.uncertainty, fit.geometry)
end

function _with_correlation_prior(fit::DrmFit, spec::CorrelationLKJPrior, row)
    data_nll = fit.nll
    objective = theta -> data_nll(theta) + _residual_correlation_prior_value(row, theta)
    pen = _residual_correlation_prior_value(row, fit.theta)
    meta = (kind=:correlation_priors, correlation_row=row, data_nll=data_nll,
            correlation_penalty=pen, log_prior=-pen, objective=objective(fit.theta),
            specs=CorrelationLKJPrior[spec])
    grad! = (g, theta) -> (g .= ForwardDiff.gradient(objective, theta))
    DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov, fit.loglik,
        fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula,
        objective, grad!, fit.ranef, :MAP, fit.reml_loglik, fit.ml_loglik,
        fit.marginal, fit.phylo_penalty, meta, fit.iterations, fit.phylo_scale,
        fit.control_info, fit.uncertainty, fit.geometry)
end

function _with_random_effect_correlation_prior(fit::DrmFit, specs, rows, correlation_row, data_nll)
    correlation_penalty = _random_effect_correlation_prior_value(correlation_row, fit.theta)
    fixed_penalty = _fixed_prior_value(rows, fit.theta)
    log_prior = -(correlation_penalty + fixed_penalty)
    kind = isempty(rows) ? :correlation_priors : :mixed_priors
    meta = (kind=kind, rows=rows, correlation_row=correlation_row,
            data_nll=data_nll, fixed_penalty=fixed_penalty,
            correlation_penalty=correlation_penalty, log_prior=log_prior,
            objective=fit.nll(fit.theta), specs=copy(specs))
    DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov, fit.loglik,
        fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula,
        fit.nll, fit.nllgrad, fit.ranef, :MAP, fit.reml_loglik, fit.ml_loglik,
        fit.marginal, fit.phylo_penalty, meta, fit.iterations, fit.phylo_scale,
        fit.control_info, fit.uncertainty, fit.geometry)
end

# Tag the integral approximation (`:LA` default, `:Laplace`, `:VA` ELBO, `:AGHQ`). Does not
# change `loglik`; the caller is responsible for putting an ELBO in that slot.
_withmarginal(fit::DrmFit, m::Symbol) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
    fit.estim_method, fit.reml_loglik, fit.ml_loglik, m, fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale,
    fit.uncertainty, fit.geometry)

# Record how many iterations the optimiser actually took. Separate from the
# `iterations` OPTION (a cap on the maximum); this is the achieved count, and it
# is what the R bridge surfaces as `fit$bridge$iterations`. Defaults to -1 --
# "not recorded" -- so a fitter that has not been wired up reports honestly
# rather than reporting 0, which would read as "converged instantly".
_withiterations(fit::DrmFit, n::Integer) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
    fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal, fit.phylo_penalty, fit.penalty, Int(n), fit.phylo_scale,
    fit.uncertainty, fit.geometry)

# Record the tip matrix a phylo field's SD is defined against (see `DrmFit.phylo_scale`).
_withphyloscale(fit::DrmFit, m::Symbol) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
    fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal, fit.phylo_penalty, fit.penalty, fit.iterations, m,
    fit.uncertainty, fit.geometry)

# Record that the caller turned standard errors off (see `DrmFit.uncertainty`).
# `se = true` leaves the fit as it is; anything that is not a `DrmFit` (a joint
# missing-data wrapper, say) passes through unchanged.
_withuncertainty(fit::DrmFit, se::Bool) = se ? fit : DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
    fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal, fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale,
    :skipped, fit.geometry)
_withuncertainty(fit, ::Bool) = fit

# Record the outcome of a geometry screen (see `DrmFit.geometry`).
_withgeometry(fit::DrmFit, g::Symbol) = DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
    fit.vcov, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
    fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal, fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale,
    fit.uncertainty, g)

# Replace the covariance, and optionally `uncertainty`, of a finished fit (the `drm`
# entry re-judges the Hessian guard's flag with it, src/vcov_guard.jl).
_withvcov(fit::DrmFit, V, uncertainty = fit.uncertainty) = DrmFit(fit.family, fit.blocks,
    fit.coefnames, fit.theta, V, fit.loglik, fit.nobs, fit.converged, fit.means, fit.obs,
    fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef, fit.estim_method,
    fit.reml_loglik, fit.ml_loglik, fit.marginal, fit.phylo_penalty, fit.penalty,
    fit.iterations, fit.phylo_scale, fit.control_info, uncertainty, fit.geometry)

"""
    niterations(fit) -> Int

Optimiser iterations actually taken, or `-1` when the fitter does not record it.

Deliberately NOT named `iterations`: `Optim.iterations` already means this, and
DRModels.jl also uses `iterations` as a fitting OPTION (the cap). Keeping the accessor
distinct stops "max allowed" and "actually taken" being confused for each other.

`-1` is not a placeholder to be filled in later on every route — it is the
honest answer for a fit that has no single outer optimiser call to count, and
it is preferred over an approximated count.

# Coverage by family

Reports `Optim.iterations(res)` from the **accepted final** outer `Optim.optimize`
result that produced `θ̂`, not the sum of earlier stages, for:
`Gaussian` (both the plain ML fixed-effects fit and the Cox–Reid REML
fixed-effects fit), `Student`, `SkewNormal`, `Poisson`, `NegBinomial2`,
`TruncatedNegBinomial2`, `Beta`, `BetaBinomial`, `Binomial`, `Gamma`,
`LogNormal`, `ZeroOneBeta`, `Tweedie`, `CumulativeLogit` — for their fixed-effects
fit and, where the family has one *and the fitter attaches a count*, its scalar
`(1 | g)` random-intercept, correlated `(1 + x | g)`, zero-inflated (`zi`),
hurdle (`hu`, NB2 and truncated Poisson), and (Poisson only) AGHQ / coordinate-spatial-range variants.
The default method on counted `_ctl_optimize` routes is LBFGS. It is not the
only method: `DRMControl(optimizer = :bfgs)` selects BFGS on qualified routes
(#1136); the fixed-effect `Beta` route may replace the initial result with an
accepted Newton polish; and two counted Laplace fitters start at BFGS and may
restart on LBFGS (Gamma/Student independent slopes, Gaussian random-slope mean
plus sigma random intercept). `niterations` reports the accepted final stage
only, which is not LBFGS-origin on those last two routes. Some structured
Gamma/Beta/sparse-Laplace SD routes wrap LBFGS in `Fminbox`; the attached
count is still that box-constrained run. The bivariate
residual routes (`Gaussian`/`Gaussian`, `Student`/`Student`,
`LogNormal`/`LogNormal`) report counts the same way; `LogNormal`'s bivariate
fit borrows the Gaussian-on-log-y optimiser run wholesale (only the reported
likelihood is Jacobian-shifted), so it carries that run's iteration count
rather than re-deriving one. `fit_mixed_family`'s cross-family latent-`rho`
route reports its own optimiser run too, but through the returned
`NamedTuple`'s `iterations` field — that route does not produce a `DrmFit`, so
`niterations` does not apply to it.

Returns `-1` (no single outer counted `Optim.optimize` attached, or no recorded
count): Gaussian's `meta_V`, `phylo`/`relmat`/`animal`/`spatial`,
multi-random-effect routes, and the Gaussian mean `(1 | g)` Woodbury route
(that last still runs LBFGS or selected BFGS, but does not attach
`Optim.iterations`; when `control` was supplied, `control_info(fit)` records
the method and stages). The Cox–Reid REML *random-intercept* route, e.g.
Poisson `(1 | g)` with `method = :REML`, also stays `-1` — its reported `θ̂`
comes from a secondary restricted refit, not the counted run, so
attributing that run's count to it would be a mismatch, not a full count. The
bivariate Gaussian `phylo`/structured (q2/q4) sparse-Laplace routes, and every
family's `phylo`/`relmat`/`animal`/coordinate-spatial random-effect routes other
than Poisson's spatial-range fit above, share the sparse augmented-state
Laplace engine (`src/sparse_*.jl`, `src/*_phylo.jl`) rather than a single
top-level `Optim.optimize` call, so there is no one iteration count to report
honestly; do not infer non-iteration (e.g. "closed form") from `-1` on these
routes — check the family/route, not just the flag. The ordinary `(1 | g)`
`marginal = :Laplace` route (Poisson, Binomial, NegBinomial2, Gamma, Beta) is
also `-1`: its `θ̂` comes from a chain of optimiser stages (LBFGS, a short
polish, a boundary polish and, when needed, Newton steps), not one counted run.
"""
niterations(fit::DrmFit) = fit.iterations

# Response-missing helpers. R's `NA_real_` may reach Julia as either `missing`
# or `NaN`, so the Gaussian response path treats both as absent observations.
function _is_response_missing(x)
    x === missing && return true
    x isa AbstractFloat && isnan(x) && return true
    return false
end

# Coerce one response cell to `Float64`, or refuse with guidance. Text columns (#1610) and
# categorical columns (e.g. `CategoricalArrays.CategoricalValue`, #1611) are not numeric
# responses and used to die as a `MethodError` from `Float64`.
function _float_response_element(xi, name::AbstractString, i::Integer)
    _is_response_missing(xi) && return NaN
    if nameof(typeof(xi)) === :CategoricalValue
        throw(ArgumentError(
            "drm: response `$name` must be a numeric vector, not a categorical column; " *
            "got CategoricalValue at row $i. For count models such as Poisson(), pass " *
            "non-negative integer counts, for example `unwrap.(y)` when the category levels " *
            "are counts, or `Vector{Int}(levelcode.(y))` only if those codes are the values " *
            "you intend. For an ordered categorical outcome use CumulativeLogit() with the " *
            "integer codes `levelcode.(y)`."))
    end
    xi isa Real && return Float64(xi)
    throw(ArgumentError(
        "drm: response `$name` must be numeric at row $i (element type $(typeof(xi))). " *
        "Coerce string codes to `Int` or `Float64`, or use an integer or floating column."))
end

function _coerce_response_column(raw; name::AbstractString="response")
    # `Inf` is not the missing-value code. Every response read (formula routes,
    # the bridge label schema, joint-missing designs) passes through here.
    _require_finite_inputs(; response=(raw, name))
    y = Vector{Float64}(undef, length(raw))
    observed = Vector{Bool}(undef, length(raw))
    # Both arrays are written unconditionally on every row (no store sits
    # inside an `if`), and the loop is bounds-checked. On Julia 1.12 (6 and 7),
    # seen on an AMD EPYC 9655 (Zen 5) and reproduced with `-C znver4`, the
    # compiler turned the earlier form, an `@inbounds` loop with
    # `observed[i] = false` / `true` in the two branches, into masked byte
    # stores that left about half of `observed` wrong for a
    # `Vector{Union{Missing,Int}}` response (also `Int32`, `UInt64`), so a fit
    # silently used too few rows. Other CPUs are untested.
    # `_check_response_coercion` below still verifies the result.
    for i in eachindex(raw)
        xi = raw[i]
        miss = _is_response_missing(xi)
        observed[i] = !miss
        y[i] = miss ? NaN : _float_response_element(xi, name, i)
    end
    _check_response_coercion(raw, y, observed, name)
    return y, observed
end

# Independent re-check of `_coerce_response_column`: a read-only pass (no
# stores) that recomputes, row by row, whether the raw cell is missing and what
# its Float64 value is, and refuses a result that disagrees. It costs one pass
# over the column. It exists because a compiler fault once produced a wrong
# mask silently (see the comment above); a wrong mask must stop the fit.
function _check_response_coercion(raw, y, observed, name)
    length(y) == length(raw) && length(observed) == length(raw) ||
        throw(ErrorException("drm: internal error coercing response `$(name)`: length mismatch"))
    for i in eachindex(raw)
        xi = raw[i]
        ok = if _is_response_missing(xi)
            !observed[i] && isnan(y[i])
        else
            observed[i] && isequal(y[i], _float_response_element(xi, name, i))
        end
        ok || throw(ErrorException(
            "drm: stopped while reading response `$(name)`: the check at row $(i) found that " *
            "the observed-row mask or value does not match your data (Julia $(VERSION)). " *
            "Your data are fine. The Julia compiler produced wrong machine code on this " *
            "computer, and drm stopped so that no model is fitted to the wrong rows. " *
            "To continue, use Julia 1.10 (LTS) or Julia 1.13, or start Julia with " *
            "`-C generic`, or convert the response to " *
            "a `Float64` column with `NaN` for missing values, for example " *
            "`Float64.(coalesce.(y, NaN))`. Please report the problem with your Julia " *
            "version and CPU model (`Sys.cpu_info()[1].model`)."))
    end
    return nothing
end

_observed_response_mask(y) = .!isnan.(Vector{Float64}(y))

# True when no entry is `missing` or `NaN`. The prior routes refuse an incomplete
# response by name; `missing` must reach that refusal, not a `Vector{Float64}`
# conversion error inside `_observed_response_mask`.
_complete_response(y) = !any(ismissing, y) && all(_observed_response_mask(y))

function _table_column(data, name::Symbol)
    if data isa NamedTuple
        return getproperty(data, name)
    elseif data isa AbstractDict
        haskey(data, name) && return data[name]
        s = String(name)
        haskey(data, s) && return data[s]
    end
    return getproperty(data, name)
end

# The successes column in `cbind(successes, failures)` must be a plain column. The
# failures may be a column (stored as a `Symbol`) or arithmetic on columns, e.g.
# `cbind(y, trials - y)` (stored as the `Expr`, evaluated row by row where the
# response is read). The `Expr` is used rather than the parsed term because
# `@formula` reads `f1 + f2` and `a * b` as sets of model terms, not as sums and
# products.
function _cbind_response_columns(lhs::FunctionTerm)
    length(lhs.args) == 2 || throw(ArgumentError(
        "bf: `cbind(successes, failures)` needs exactly two response columns; got `$(lhs.exorig)`."))
    lhs.args[1] isa Term || throw(ArgumentError(
        "bf: the successes in `cbind(successes, failures)` must be a plain column; compute " *
        "`$(lhs.exorig.args[2])` as a column of `data` first and use its name."))
    lhs.args[2] isa Term && return lhs.args[1].sym, lhs.args[2].sym
    failures = lhs.exorig.args[3]
    _is_column_arithmetic(failures) && !isempty(_response_symbols(failures)) || throw(ArgumentError(
        "bf: the failures in `cbind(successes, failures)` must be a column or `+`, `-`, `*`, `/` " *
        "arithmetic on columns, such as `trials - y`; compute `$failures` as a column of `data` " *
        "first and use its name."))
    return lhs.args[1].sym, failures
end

const _RESPONSE_ARITHMETIC = Dict{Symbol,Function}(:+ => +, :- => -, :* => *, :/ => /)

_is_column_arithmetic(::Any) = false
_is_column_arithmetic(::Union{Symbol,Real}) = true
_is_column_arithmetic(ex::Expr) = ex.head === :call && length(ex.args) >= 2 &&
    haskey(_RESPONSE_ARITHMETIC, ex.args[1]) && all(_is_column_arithmetic, ex.args[2:end])

# The data columns a response is computed from.
_response_symbols(::Any) = Symbol[]
_response_symbols(name::Symbol) = Symbol[name]
_response_symbols(ex::Expr) = unique(reduce(vcat, map(_response_symbols, ex.args[2:end]); init=Symbol[]))

# The values of a response: a column of `data`, or arithmetic on its columns.
_response_column(data, name::Symbol) = _table_column(data, name)
_response_column(data, value::Real) = value
_response_column(data, ex::Expr) =
    broadcast(_RESPONSE_ARITHMETIC[ex.args[1]], (_response_column(data, a) for a in ex.args[2:end])...)

function _replace_table_column(data, name::Symbol, replacement)
    cols = Tables.columntable(data)
    names = Tuple(Symbol(k) for k in keys(cols))
    vals = map(names) do k
        k === name ? replacement : getproperty(cols, k)
    end
    return NamedTuple{names}(Tuple(vals))
end

# #1659: does a categorical term of `sch` miss a level that only unobserved rows carry?
function _levels_only_on_unobserved_rows(sch, rhs, data, observed)
    sch isa StatsModels.Schema || return false
    cols = _rhs_columns(rhs)
    cols === nothing && return false
    for (_, t) in pairs(sch.schema)
        t isa StatsModels.CategoricalTerm && t.sym in cols || continue
        col = _table_column(data, t.sym)
        col isa AbstractVector || continue
        seen = Set(v for v in col[observed] if !ismissing(v))
        any(l -> !(l in seen), t.contrasts.levels) && return true
    end
    return false
end

# Rows whose categorical values are all levels of `sch`.
function _rows_with_schema_levels(sch, rhs, data, n)
    known = trues(n)
    sch isa StatsModels.Schema || return known
    cols = _rhs_columns(rhs)
    cols === nothing && return known
    for (_, t) in pairs(sch.schema)
        t isa StatsModels.CategoricalTerm && t.sym in cols || continue
        col = _table_column(data, t.sym)
        col isa AbstractVector || continue
        known .&= [ismissing(v) || v in t.contrasts.levels for v in col]
    end
    return known
end

# Build a design matrix for one parameter's RHS. We reuse the response as a
# dummy LHS so the formula is valid for `schema`/`modelcols`, then keep only the
# predictor matrix. If the real response contains `missing` / `NaN`, the formula
# builder gets a numeric placeholder column while the returned `y` keeps `NaN`
# at unobserved response positions.
function _design(response::Symbol, rhs, data; schema_cache = nothing, schema_key = nothing,
                 store_schema::Bool = true)
    _check_r_colon_interactions(rhs, response)
    # #938 backstop: a route that applies an offset strips it (`_extract_offset`)
    # before it builds a design. One that still reaches here was not held at
    # coefficient 1 (for example `x * offset(z)`), so refuse it rather than
    # estimate it as an ordinary column.
    _has_offset_term(rhs) &&
        throw(ArgumentError("drm: `offset(...)` in `$(response) ~ $(rhs)` cannot be held " *
            "fixed at coefficient 1 on this route, so it is refused rather than estimated as " *
            "an ordinary covariate. Use one top-level `offset(z)` term in the mean formula. " *
            "See issue #938."))
    raw_response = _table_column(data, response)
    y_response, observed = _coerce_response_column(raw_response; name=String(response))
    # Predict reuses the training schema and names a missing column, a `missing`
    # cell, or an unseen level before the generic non-finite check (#1015).
    # A fit still rejects those cells here, before the schema is built.
    reused_training_schema = schema_cache !== nothing && haskey(schema_cache[], schema_key)
    # #predict-newdata: a fitter that never wrote `schema_key` leaves only the
    # factor-level catalogue `drm` recorded before the fit. A read-only call
    # (`store_schema = false`, the predict paths) then rebuilds the training
    # contrasts from those levels instead of from the rows of `newdata`.
    level_hints = (reused_training_schema || store_schema || schema_cache === nothing) ? nothing :
        _catalogue_contrasts(schema_cache, rhs)
    input_ctx = store_schema ? "drm" : "predict"
    reused_training_schema || level_hints !== nothing ||
        _require_finite_predictor_columns(rhs, data, response; context=input_ctx, observed=observed)
    # Only rows that stay in the fit. A missing/NaN response is dropped later
    # (`_fit_observed_response_rows`, `_fit_fixed_gaussian_missing_response`);
    # a NaN predictor on that same row is dropped with it.
    # A response column typed `Union{Missing,Float64}` is replaced even when every row is observed:
    # StatsModels would otherwise build its dummy response as a CategoricalTerm whose levels are the
    # fitted responses, and a later `modelcols` on rows with another response (a `0.0` filler) fails
    # with `KeyError`.
    design_data = (all(observed) && !(Missing <: eltype(raw_response))) ? data :
        _replace_table_column(data, response, ifelse.(observed, y_response, 0.0))
    design_data = _narrow_design_columns(rhs, design_data, response)
    ft = FormulaTerm(Term(response), rhs)
    # The 3-arg apply_schema with a StatisticalModel context adds R's implicit
    # intercept (so `y ~ x` means `y ~ 1 + x`, matching drmTMB); explicit
    # `1 + x` / `0 + x` are respected. `schema_cache`/`schema_key`, when given
    # (issue #609 item 1), make this call read-through a cache keyed by
    # distributional parameter: the FIRST call (at fit time, `data` = training
    # data) computes the schema and stores it; a later call with the same key
    # (`predict`/`predict_parameters` on `newdata`) reuses that TRAINING schema
    # instead of rebuilding factor contrasts/levels from whatever rows `newdata`
    # happens to contain. `store_schema = false` (the predict paths) reads the
    # cache but never writes to it, so a prediction on a fit whose fitter did not
    # populate the cache cannot plant a NEWDATA schema that later calls would
    #     mistake for the training one.
    if level_hints !== nothing
        # The same column, missing-value and unseen-level refusals as a cached
        # schema, raised before StatsModels can fail on them.
        _check_newdata_against_schema(rhs, nothing, design_data, response, schema_key)
        _check_unseen_levels(level_hints, rhs, design_data, schema_key)
    end
    sch = if reused_training_schema
        schema_cache[][schema_key]
    elseif level_hints !== nothing
        _catalogue_schema(ft, design_data, level_hints)
    else
        s = schema(ft, design_data)
        # #1659: a factor level seen only on rows with a missing response is not part of the
        # fit (complete cases first, then the level set, as in R's `model.frame`).
        if !all(observed)
            lost = _levels_only_on_unobserved_rows(s, rhs, design_data, observed)
            lost && (s = schema(ft, _subset_rows_narrowed(Tables.columntable(design_data), observed)))
        end
        (store_schema && schema_cache !== nothing) && (schema_cache[][schema_key] = s)
        s
    end
    # `poly(x, d)`: add the stored training basis (one per fit, shared by fit and `predict`).
    reused_training_schema || _add_poly_schema!(sch, rhs, design_data, schema_cache, store_schema)
    # #1015: name the actual problem (a missing column, a missing value, a level
    # the training schema never saw) before `modelcols`, instead of reporting
    # every `modelcols` failure as an unseen factor level.
    reused_training_schema && _check_newdata_against_schema(rhs, sch, design_data, response, schema_key)
    predict_build = reused_training_schema || level_hints !== nothing
    ft = apply_schema(ft, sch, StatisticalModel)
    # Rows whose factor level the schema lacks (#1659) are all unobserved rows; they get NaN
    # design rows, which the observed-rows fit never reads.
    known = predict_build ? trues(length(y_response)) : _rows_with_schema_levels(sch, rhs, design_data, length(y_response))
    _, X = try
        if all(known)
            modelcols(ft, design_data)
        else
            _, Xk = modelcols(ft, _subset_rows_narrowed(Tables.columntable(design_data), known))
            Xk = Xk isa AbstractMatrix ? Matrix{Float64}(Xk) : reshape(Float64.(collect(Xk)), :, 1)
            Xf = fill(NaN, length(known), size(Xk, 2))
            Xf[known, :] = Xk
            (nothing, Xf)
        end
    catch e
        if predict_build
            throw(ArgumentError("predict: could not build the `$(schema_key)` design matrix " *
                "from `newdata`: " * sprint(showerror, e)))
        else
            _rethrow_formula_build_hint(e)
        end
    end
    Xm = try
        X isa AbstractMatrix ? Matrix{Float64}(X) : reshape(Float64.(collect(X)), :, 1)
    catch e
        _rethrow_formula_build_hint(e)
    end
    names = String.(vec(StatsModels.coefnames(ft.rhs)))
    # Catches a finite column that a transform (`log`, `I(1 / x)`, …) turned
    # non-finite. Plain `NaN`/`Inf` columns are already named above. The same
    # observed-row mask: a transform that is non-finite only on a dropped
    # response row is not an error.
    _require_finite_inputs(; predictors=(Xm, names), context=input_ctx, observed=observed)
    # #1649: the same terms with every numeric predictor centred, built only if the Hessian
    # guard asks for it (`_centring_map`).
    if predict_build || !all(known)
        _note_design_norms!(names, Xm)
    else
        skip = Symbol[response]
        polys = Any[]
        _collect_poly_terms!(polys, rhs)
        append!(skip, first(_poly_args(t)) for t in polys)
        _note_design_norms!(names, Xm, () -> _centring_candidates(ft, sch, design_data, skip),
                            (vars, squares = Tuple{Symbol,Symbol}[]) ->
                                _centred_design(ft, design_data, vars, observed, squares),
                            vars -> _square_pairs(design_data, vars, observed))
    end
    return y_response, Xm, names
end

# #1111: a predictor typed `Union{Missing,T}` that holds no `missing` would reach
# StatsModels as a non-`Number` vector and be dummy-coded as a factor. Narrow
# those columns to `T` (what `StatsModels.missing_omit` does in a `ModelFrame`);
# `Vector{Any}` columns, such as the bridge's R `factor(x)`, are left alone.
function _narrow_design_columns(rhs, data, response::Symbol)
    cols = _rhs_columns(rhs)
    cols === nothing && return data
    narrowed = Dict{Symbol,Any}()
    for c in cols
        c === response && continue
        _has_table_column(data, c) || continue
        col = _table_column(data, c)
        new = _narrow_nomissing(col)
        new === col || (narrowed[c] = new)
    end
    isempty(narrowed) && return data
    for (c, v) in narrowed
        data = _replace_table_column(data, c, v)
    end
    return data
end

# Predictor columns named by a fixed-effect RHS. Grouping factors stripped by
# `_split_ranef` never reach here. Non-numeric columns (factors) are skipped
# by the checker; `missing` / `NaN` / `Inf` in a numeric column are not.
function _finite_input_symbols(term, out::Vector{Symbol}=Symbol[])
    if term isa Term
        push!(out, term.sym)
    end
    if term isa Union{Tuple,AbstractVector}
        for t in term
            _finite_input_symbols(t, out)
        end
        return out
    end
    if hasproperty(term, :terms)
        terms = getproperty(term, :terms)
        if terms isa Union{Tuple,AbstractVector}
            for t in terms
                _finite_input_symbols(t, out)
            end
        end
    end
    if hasproperty(term, :args)
        args = getproperty(term, :args)
        if args isa Union{Tuple,AbstractVector}
            for t in args
                _finite_input_symbols(t, out)
            end
        end
    end
    return out
end

function _require_finite_predictor_columns(rhs, data, response::Symbol;
                                          context::AbstractString="drm", observed=nothing)
    seen = Set{Symbol}()
    for sym in _finite_input_symbols(rhs)
        sym === response && continue
        sym in seen && continue
        push!(seen, sym)
        col = try
            _table_column(data, sym)
        catch e
            # The symbol is not a column. The schema error from `modelcols` is
            # the one to surface. A lookup bug is not a missing column.
            _missing_column_lookup(e) || rethrow()
            continue
        end
        col isa AbstractArray || continue
        _require_finite_inputs(; predictors=(col, String(sym)), context=context,
                               observed=observed)
    end
    return nothing
end

function _missing_column_lookup(e)::Bool
    e isa KeyError && return true
    e isa ArgumentError && return true
    # Julia 1.12+ throws `FieldError` (not `ErrorException`) for a missing
    # NamedTuple field.
    @static if isdefined(Base, :FieldError)
        e isa Base.FieldError && return true
    end
    if e isa ErrorException
        return occursin("not found", e.msg) || occursin("no field", e.msg)
    end
    return false
end

# Columns a fixed-effect RHS reads (`StatsModels.termvars`), or `nothing` when the
# RHS holds something termvars cannot walk (then the checks below are skipped and
# `modelcols` reports whatever it finds).
_rhs_columns(rhs) = try
    unique(StatsModels.termvars(rhs))
catch
    nothing
end

_has_table_column(data, name::Symbol) =
    data isa NamedTuple ? haskey(data, name) :
    data isa AbstractDict ? (haskey(data, name) || haskey(data, String(name))) :
    name in propertynames(data)

# Pre-`modelcols` checks of `newdata` against a reused TRAINING schema (#1015).
# Each failure gets its own message; anything these checks do not cover still
# reaches `modelcols`, whose error is passed through under a neutral headline.
# Reserved `schema_cache` key: the factor levels of the training data, by column.
const _FACTOR_LEVELS_KEY = :__factor_levels__

# A fit never writes to the formula object the user passed: `@drm_entry` replaces it by a copy with an
# EMPTY schema cache (`_fit_formula`), and that copy is what the fit stores as `fit.formula`. The cache
# (training schema per parameter, factor levels, `poly` bases) therefore belongs to the fit. A call that
# re-enters `drm` with the very formula copy of the fit it is part of (the missing-response wrappers,
# bivariate delegation) keeps it, so the control scope (keyed to the formula object) and the cache
# stay shared inside one fit.
const _FIT_FORMULA_KEY = :_drm_fit_formula
function _fit_formula(f)
    hasproperty(f, :schema_cache) || return f
    get(task_local_storage(), _FIT_FORMULA_KEY, nothing) === f && return f
    return _fresh_formula_cache(f)
end
_fresh_formula_cache(f::DrmFormula) =
    DrmFormula(f.response, f.forms, f.response2, Ref(Dict{Symbol,Any}()), f.sd_targets)

# Record, before a fit, the levels StatsModels would give every categorical
# column the formula uses. Most non-Gaussian fitters build their designs without
# the `schema_cache`, so this catalogue is all `predict` has to rebuild the
# fitted contrasts from. It is written into the fit's own copy of the formula
# (`_fit_formula`), once per fit. Never throws: an unreadable table just records nothing.
function _record_factor_levels!(f, data)
    hasproperty(f, :schema_cache) && hasproperty(f, :forms) || return nothing
    try
        cols = Set{Symbol}()
        for (_, rhs) in f.forms
            c = _rhs_columns(rhs)
            c === nothing || union!(cols, c)
        end
        tbl = Tables.columntable(data)
        levs = Dict{Symbol,Vector{Any}}()
        for c in cols
            haskey(tbl, c) || continue
            col = tbl[c]
            col isa AbstractVector || continue
            nonmissingtype(eltype(col)) <: Real && continue
            term = StatsModels.concrete_term(Term(c), col, nothing)
            term isa StatsModels.CategoricalTerm || continue
            levs[c] = collect(Any, term.contrasts.levels)
        end
        f.schema_cache[][_FACTOR_LEVELS_KEY] = levs
    catch
    end
    _record_poly_bases!(f, data)
    _record_predictor_digest!(f, data)   # #1562
    _record_group_levels!(f, data)       # #1564
    _record_simulation_groups!(f, data)
    return nothing
end

# The fitted levels of every catalogued factor of `rhs`, or `nothing` when the
# fit recorded none.
function _catalogue_contrasts(schema_cache, rhs)
    levs = get(schema_cache[], _FACTOR_LEVELS_KEY, nothing)
    levs isa Dict || return nothing
    cols = _rhs_columns(rhs)
    cols === nothing && return nothing
    hints = Dict{Symbol,Any}()
    for c in cols
        haskey(levs, c) && (hints[c] = levs[c])
    end
    return isempty(hints) ? nothing : hints
end

# A schema whose factors carry the fitted levels (dummy coding on the first
# level, as at fit time) and whose other terms come from `data`. `schema(ft, data,
# hints)` cannot do this: `ContrastsMatrix` insists the data hold every level.
function _catalogue_schema(ft, data, levs)
    dt = Tables.columntable(data)
    none = Dict{Symbol,Any}()
    entries = Pair{Term,StatsModels.AbstractTerm}[]
    for t in filter(StatsModels.needs_schema, StatsModels.terms(ft))
        push!(entries, t => (haskey(levs, t.sym) ?
            StatsModels.CategoricalTerm(t.sym, StatsModels.ContrastsMatrix(StatsModels.DummyCoding(), levs[t.sym])) :
            StatsModels.concrete_term(t, dt, none)))
    end
    return StatsModels.Schema(entries...)
end

# The unseen-level refusal of `_check_newdata_against_schema`, for the catalogue.
function _check_unseen_levels(hints, rhs, data, key)
    for (c, levs) in hints
        _has_table_column(data, c) || continue
        col = _table_column(data, c)
        col isa AbstractVector || continue
        unseen = unique(filter(v -> !any(l -> isequal(l, v) || l == v, levs), col))
        isempty(unseen) ||
            throw(ArgumentError("predict: `newdata` column `$c` contains level(s) " *
                join(string.(unseen), ", ") * " not seen when the model was fitted (parameter " *
                "`$key`; fitted levels: " * join(string.(levs), ", ") * "). Refit including " *
                "that level, or drop the offending rows from `newdata`."))
    end
    return nothing
end

# drmTMB 0.8.1 refusal when `predict(fit, newdata)` sees a missing mean-formula predictor
# (gap-map v2 cells K|*; issue #1498). The R-only emmeans hint is omitted.
_predict_missing_required_predictor(col::Symbol) =
    throw(ArgumentError(_predict_missing_required_predictor_msg(col)))

function _check_newdata_against_schema(rhs, sch, data, response::Symbol, key)
    cols = _rhs_columns(rhs)
    cols === nothing && return nothing
    for c in cols
        c === response && continue
        _has_table_column(data, c) ||
            throw(ArgumentError("predict: column `$c` (used by the `$key` formula) is missing " *
                                "from `newdata`."))
        col = _table_column(data, c)
        col isa AbstractVector || continue
        any(ismissing, col) && _predict_missing_required_predictor(c)
    end
    sch isa StatsModels.Schema || return nothing
    for (_, t) in pairs(sch.schema)
        t isa StatsModels.CategoricalTerm || continue
        t.sym in cols || continue
        col = _table_column(data, t.sym)
        col isa AbstractVector || continue
        levs = t.contrasts.levels
        unseen = unique(filter(v -> !any(l -> isequal(l, v) || l == v, levs), col))
        isempty(unseen) ||
            throw(ArgumentError("predict: `newdata` column `$(t.sym)` contains level(s) " *
                join(string.(unseen), ", ") * " not seen when the model was fitted (parameter " *
                "`$key`; fitted levels: " * join(string.(levs), ", ") * "). Refit including " *
                "that level, or drop the offending rows from `newdata`."))
    end
    return nothing
end

"""
    drm(formula::DrmFormula, family; data) -> DrmFit

Fit a distributional regression model by maximum likelihood. A formula bundle
has one linear predictor per distributional parameter:

```julia
fit = drm(bf(@formula(y ~ x1), @formula(sigma ~ x1)), Gaussian(); data = dat)
```

Univariate Gaussian fits support fixed effects plus the structured-effect
markers documented under [`phylo`](@ref), [`spatial`](@ref), [`animal`](@ref),
[`relmat`](@ref), and [`meta_V`](@ref).

`ids = …` labels the rows of the relatedness matrix `A` of an `animal(1 | g)`
term, so `A` is matched to the data by label instead of by order of first
appearance (see [`animal`](@ref)).
Likewise `ids = …` labels the rows of `coords` of a `spatial(1 | site)` term (or
`coords` is a `Dict` keyed by site label); see [`spatial`](@ref).

## `algorithm` and `sparse` — solver selection

`algorithm` (default `:auto`) and `sparse` choose how the model is fit:

- `:auto` (default) — uses the all-node sparse L-BFGS route for the
  Gaussian phylogenetic-mean cell (`phylo(1 | g)` on mean with `sigma ~ 1`).
  For phylogenetic location-scale-scale models (`sd(species, phylogenetic) ~ z`),
  `:auto` selects the O(p) sparse augmented GMRF engine when G > 500 species
  and the dense scaled-covariance engine for smaller trees. Other Gaussian cells
  keep their cell-specific default fitters.
- `:gls`, `:lbfgs` — legacy dense leaf-covariance fitters for the Gaussian
  phylogenetic-mean cell and aliases for the usual default fitters elsewhere.
  With `method = :REML` and random effects on the mean, `:auto` uses AI-REML, and for `sigma ~ 1`
  with a single `relmat(1 | g)`, `animal(1 | g)` or `spatial(1 | g)` it decomposes the relatedness
  matrix once and then searches over one ratio of SDs. `:lbfgs` keeps the L-BFGS search. All
  maximise the same restricted likelihood. `:auto` falls back to L-BFGS if its own search
  fails or does not converge. `g_tol` applies to the L-BFGS search only.
- `:em` — force the all-node sparse conjugate-EM route for the Gaussian
  phylogenetic-mean cell. It reaches the same MLE as the dense GLS fit (same β,
  residual σ, and marginal logLik) via closed-form E/M steps with exact O(p)
  Takahashi traces. Any other model cell raises a clear `ArgumentError`.
  The EM path has **no coefficient vcov** (the M-steps are closed-form), so
  `vcov(fit)` is filled with `NaN`s. Refit with `:gls` for dense-fit Wald
  inference. `re_sd(fit)` reports the EM's Brownian phylo SD `σ_phy` (a
  different scale from the GLS fit's correlation-matrix `σ_s`).
- `:sparse` — force the verified sparse structured-Gaussian route where one is
  implemented, including the two-structured `phylo + animal/relmat` sparse path
  and the O(p) sparse phylogenetic location-scale-scale engine.
- `:sparse_lbfgs` — force the default all-node sparse L-BFGS route for the
  Gaussian phylogenetic-mean cell, or the O(p) augmented-state Takahashi selected
  inverse engine for phylogenetic location-scale-scale models.
- `sparse = true` — keyword alias to select sparse solvers (e.g. for whole-tree
  phylogenetic LSS or two-structured Gaussian models).

```julia
fit = drm(bf(@formula(y ~ x + phylo(1 | sp)), @formula(sigma ~ 1)), Gaussian();
          data = dat, tree = tree)
```

Bivariate Gaussian fits use [`BivariateDrmFormula`](@ref); with no structured
marker they fit the residual `rho12` model, and with shared `phylo(1 | group)`
markers on `mu1`, `mu2`, `sigma1`, and `sigma2` they route to the verified q=4
phylogenetic engine.

## `method` — ML (default) or REML

`method` (default `:ML`) selects the estimator. `:REML` is opt-in and is
implemented for:
(a) the fixed-effect Gaussian location–scale cell,
(b) a single Gaussian mean random intercept `(1 | g)` using the Woodbury identity,
(c) Location–Scale–Scale (LSS) models (`sd(g) ~ z`, `sd(species, phylogenetic) ~ z`,
    and multi-component LSS models), and
(d) the bivariate q=4 PLSM Laplace engine (`reml_q4`), and
(e) the Gaussian `phylo(1 | g)`-on-`sigma` location–scale routes (scale-only,
    separate, and `phylo_coupled = true`), where one joint Laplace approximation
    integrates the phylo effects and BOTH the mean and scale fixed effects — the
    restricted likelihood native drmTMB maximises, and
(f) the Gaussian structured q2 SD routes `kind(1 + x | g)` with one `sd(g, level,
    coef(...))` formula per coefficient (labelled or not, fixed-effect `sigma` of any shape),
(g) any other set of Gaussian random effects on the mean that ML fits, with fixed effects on
    `sigma`: random slopes, correlated blocks, several terms, structured terms alone or (except
    `spatial`) beside ordinary ones, and `meta_V`. `β_μ` is integrated out exactly (`0.5·logdet(Xμ′V⁻¹Xμ) −
    0.5·pμ·log 2π`), and
(h) one ordinary random intercept on `sigma`, `sigma ~ … + (1 | g)`, with a fixed-effect
    mean (#2180): one joint Laplace approximation over the sigma effects and both
    coefficient blocks, as native drmTMB.

A random effect on `sigma` other than (e), (h), and the labelled `(1 | p | g)` pair, an ordinary correlated block
with `sd()` formulas, and temporal terms stay rejected. REML likelihoods are
not comparable across fixed-effect structures.

## `marginal`: how a random effect on `sigma` is integrated

`marginal = :LA` (the default) leaves every route unchanged; a random intercept
on `sigma`, `sigma ~ 1 + (1 | g)`, is then integrated by 32-node Gauss–Hermite
quadrature. `marginal = :Laplace` integrates it by the Laplace approximation
instead, which is what drmTMB computes for this model; the fit is tagged
`fit.marginal === :Laplace`. `:Laplace` requires a fixed-effect mean and
maximum likelihood and is refused on every other Gaussian model.

The two names are not synonyms. `:LA` means "the default integrator for this
route", which is not always the Laplace approximation (here it is Gauss–Hermite
quadrature; wherever the Gaussian marginal is closed-form it is exact).
`:Laplace` always means the Laplace approximation drmTMB computes. Bootstrap
refits of a `:Laplace` fit use `:Laplace` too.

## Missing response handling

Incomplete responses (`missing` or `NaN` in `y`) are supported under the
observed-rows pattern (matching `response = "include"` in the R bridge).
`missing = miss_control(response = "include")` is accepted on these routes: the fit is the
observed-rows fit, reported without the "dropped" notice, and a `missing` predictor is then an
`ArgumentError`, as in drmTMB. `response = "drop"` is accepted too and is the default behaviour; the all-default
`miss_control()` (response `"fail"`) stays refused on a formula without `mi(x)`. `fitted`, `residuals` and `sigma` return the rows
used, not one value per input row.
`Inf` and `-Inf` are not missing values: they raise `ArgumentError` naming
the response column and the row. A non-finite predictor on an *observed* row,
or a non-finite offset or coordinate, raises the same way, naming that
argument. A non-finite predictor on a row whose response is `missing` or
`NaN` is dropped with that row. `predict` on `newdata` that does not carry
the response checks every row, so a `NaN` predictor there is an error rather
than a `NaN` prediction. A returned fit never
has `converged = true` when its log-likelihood is non-finite or a failed-fit
sentinel (`-1e18` or `-floatmax`) or when any coefficient is non-finite.
For Location-Scale-Scale models, the group index and scale design Z_g
are parameterised over all G levels, while the likelihood is evaluated on
observed rows. With a `(… | g)` random effect or `meta_V(...)` and no
structured term, rows with a missing response are dropped, with a warning
that gives the count.

## Missing predictor handling

Rows with a `missing` predictor value are dropped before the fit, with a
warning that gives the count, so the fit uses the complete cases (R's
`na.omit`, which is what drmTMB does). `nobs(fit)` counts the rows used. A
`relmat`/`animal`/`spatial` term whose level order the drop would change is
refused instead, because its matrix is matched to the levels by position.
Under `miss_control(response = "include")` a `missing` predictor is refused, not dropped.
An `mi(x)` joint formula models its missing predictors rather than dropping
them.
"""
@drm_entry function drm(f::DrmFormula, fam::Gaussian; kwargs...)
    # #974: a dense known sampling covariance is consumed by the BIVARIATE
    # route only; on this route `V` used to end in a bare MethodError.
    haskey(kwargs, :V) &&
        throw(ArgumentError("drm: `V = …` (a dense known sampling covariance) is supported " *
            "for the bivariate Gaussian route only, `bf(mu1 = …, mu2 = …, …)` with " *
            "`meta_vcov_bivariate`. For a univariate model, known diagonal sampling variances " *
            "go in the formula as `meta_V(v)`; a dense univariate `V` is not implemented yet."))
    if haskey(kwargs, :se)
        accepted = collect(Symbol, _accepted_kwargs(_drm_gaussian_fit, f, fam))
        for k in (:control, :weights)
            k in accepted || push!(accepted, k)
        end
        mu_rhs = nothing
        for (p, r) in f.forms
            p === :mu && (mu_rhs = r)
        end
        # Refuse user `se = …` off the offset shift path (wave-6 (d)); response name is irrelevant.
        # On `offset(...)` fits, `se` is stripped below and applied via `_withuncertainty` (#1337).
        on_offset_path = mu_rhs !== nothing && _has_offset_term(mu_rhs)
        !on_offset_path && _refuse_unsupported_kwargs((:se,), f, fam, accepted)
    end
    # #938: `offset(z)` on the identity-link mean is a known additive constant, so
    # the fit of `y ~ x + offset(z)` is exactly the fit of `y - z ~ x` (the same
    # likelihood and the same estimates). Fit the shifted response, then put the
    # offset back into the fitted means and the observed response.
    # #936: the simple fixed-effect / `(1 | g)` ML fit of a response whose SD is far from 1
    # is fitted on y / sd(y) and mapped back (src/rescale_response.jl); `nothing` = not that slice.
    # P53c: resolve `missing = miss_control(response = ...)` first, so the response policy is
    # not a keyword that takes the fit off the rescaled route (the fit must not depend on it).
    kwargs, include_response = _univariate_response_policy(f, kwargs)
    plan = _y_rescale_plan(f, fam, kwargs, (:data, :g_tol))
    if plan !== nothing
        kw_s = merge((; kwargs...), (; data = plan.data))
        # Under `maxit` / `start` / `multi_start` the same rescaled fit runs inside the control
        # scope, and what the scope recorded is mapped back with the fit (#1508).
        fit_r = _y_rescale_scoped(plan) do
            fit_s = _apply_design_rank(_warn_variance_boundary(_gaussian_fit_on_engine(f, fam; kw_s...)))
            _y_rescale_restore(fit_s, plan)
        end
        if fit_r !== nothing
            include_response && _record_included_response!(fit_r)
            return _with_prior_table_input(fit_r, get(kwargs, :priors, nothing))
        end
    end
    f_fit, kw_fit, off = _with_included_response(include_response) do   # the offset shift drops rows too
        _gaussian_offset_shift(f, fam, kwargs)
    end
    # `_drm_gaussian_fit` does not take `se`; strip only on the offset path (refusal above otherwise).
    strip_se = haskey(kwargs, :se) && off !== nothing
    kw_inner = strip_se ? (; (p for p in pairs(kw_fit) if p.first !== :se)...) : kw_fit
    # The residual-variance / structured-variance BOUNDARY advisory (#724, #697) is
    # attached here, once, rather than in each of the fitter's return paths.
    fit = _with_included_response(include_response) do   # P53c: `response = "include"` is silent
        _apply_design_rank(_warn_variance_boundary(_gaussian_fit_on_engine(f_fit, fam; kw_inner...)))
    end
    if off !== nothing
        fit = _gaussian_offset_restore(fit, f, off)
    end
    include_response && (fit = _mark_included_response_rows(fit, f, kwargs[:data]))
    include_response && _record_included_response!(fit)
    strip_se && (fit = _withuncertainty(fit, kwargs[:se]))
    return _with_prior_table_input(fit, get(kwargs, :priors, nothing))
end

# #938: strip a top-level `offset(...)` from the Gaussian mean and subtract it from
# the response. Returns `(formula, kwargs, offset)`, the inputs unchanged (and
# `nothing`) without an offset. Only the fixed-effects mean (with an optional
# `meta_V(v)`) is covered: a random or structured term, an `sd()` part, a joint `mi()` model, missing
# a non-default `marginal` refuse it by name. Missing/NaN responses are
# listwise-dropped with a warning (`_drop_missing_response_rows`), like other
# Gaussian routes.
# True when a right-hand side carries any `(… | g)` random-effect term.
function _rhs_has_bar(rhs)
    terms = rhs isa Tuple ? collect(rhs) : Any[rhs]
    return any(t -> t isa FunctionTerm && t.f === (|), terms)
end

function _gaussian_offset_shift(f::DrmFormula, fam, kwargs)
    mu_rhs = nothing
    for (p, r) in f.forms
        p === :mu && (mu_rhs = r)
    end
    (mu_rhs !== nothing && _has_offset_term(mu_rhs)) || return f, kwargs, nothing
    haskey(kwargs, :data) || return f, kwargs, nothing     # the missing-`data` error is raised downstream
    # #1382: narrow to complete predictors (including the offset column) before
    # building the offset vector — same as `_drop_missing_predictor_rows` inside
    # `_drm_gaussian_fit`, but offset shift runs earlier.
    kwargs = merge((; kwargs...), (; data = _drop_missing_predictor_rows(f, kwargs[:data])))
    _has_joint_mi(f) && _refuse_offset_route(fam, "a joint `mi()` missing-predictor model")
    _, re, mv, st = _split_ranef(mu_rhs; allow_phylo_slope = true, allow_temporal = true)
    # `meta_V(v)` on its own is admitted: the known sampling variances do not involve
    # the response, so the shifted-response fit is the same likelihood (drmTMB cell H|meta|offset).
    # One ordinary `(1 | g)` is the same shift with the group integral unchanged (#1337).
    if !isempty(re)
        _refuse_offset_unless_ordinary_intercept!(fam, re, st, mv)
    elseif st !== nothing
        _refuse_offset_route(fam, "a structured term on the mean")
    end
    # `meta_V` + offset under REML is not verified against drmTMB, so it is refused here.
    mv === nothing || get(kwargs, :method, :ML) === :ML ||
        _refuse_offset_route(fam, "`meta_V` with `method = :$(kwargs[:method])` (offsets with `meta_V` are ML only)")
    for (p, r) in f.forms
        p === :mu && continue
        _, re2, mv2, st2 = _split_ranef(r; allow_phylo_slope = true, allow_temporal = true)
        (isempty(re2) && mv2 === nothing && st2 === nothing) ||
            _refuse_offset_route(fam, "a random or structured term on `$p`")
    end
    isempty(_sd_parts(f)) || _refuse_offset_route(fam, "an `sd()` variance part")
    get(kwargs, :marginal, :LA) === :LA ||
        _refuse_offset_route(fam, "`marginal = :$(kwargs[:marginal])`")
    rhs_fixed, offset_term = _extract_offset(mu_rhs)
    offset_term === nothing && return f, kwargs, nothing  # nested only: the `_design` backstop refuses it
    data = _drop_missing_response_rows(f, kwargs[:data])
    kwargs = merge((; kwargs...), (; data = data))
    raw = _table_column(data, f.response)
    off = _offset_for_fit(fam, offset_term, data, length(raw))
    forms = Pair{Symbol,Any}[p => (p === :mu ? rhs_fixed : r) for (p, r) in f.forms]
    f_shift = DrmFormula(f.response, forms, f.response2, f.schema_cache)
    data_shift = _replace_table_column(data, f.response, Float64.(raw) .- off)
    # The shifted fit belongs to the caller's control / weights scope, which is
    # keyed to the formula object (`_drm_run_controlled`).
    scope = _active_control_scope()
    scope !== nothing && scope.formula === f && (scope.formula = f_shift)
    return f_shift, merge((; kwargs...), (; data = data_shift)), off
end

# #938: undo the response shift on the fit: the fitted means and the observed
# response gain the offset back, and the fit keeps the user's formula, so
# `predict(fit, newdata)` strips the offset and adds it from `newdata`.
function _gaussian_offset_restore(fit::DrmFit, f_orig::DrmFormula, off::Vector{Float64})
    (length(fit.means[:mu]) == length(off) && length(fit.obs[:mu]) == length(off)) ||
        error("Gaussian(): internal error restoring `offset(...)` (#938): the fitted means " *
              "are not one per observation")
    fit.means[:mu] = fit.means[:mu] .+ off
    fit.obs[:mu] = fit.obs[:mu] .+ off
    return _withformula(fit, f_orig)
end

# `algorithm = :lbfgs` with REML asks every fitter below for its L-BFGS search in place of AI-REML.
function _gaussian_fit_on_engine(f, fam; kw...)
    get(kw, :algorithm, :auto) === :lbfgs && get(kw, :method, :ML) === :REML || return _drm_gaussian_fit(f, fam; kw...)
    return _with_reml_engine(() -> _drm_gaussian_fit(f, fam; kw...), _REMLEngine(:lbfgs))
end

function _drm_gaussian_fit(f::DrmFormula, fam::Gaussian; data, K = nothing, A = nothing, Ainv = nothing, tree = nothing, coords = nothing, g_tol::Real = 1e-8, algorithm::Symbol = :auto, method::Symbol = :ML, profile_ci::Bool = false, phylo_coupled::Bool = false, penalty = nothing, sparse = nothing, impute = nothing, missing = nothing, marginal::Symbol = :LA, ids = nothing, priors = nothing)
    f = _default_structured_q2_sd(f, fam; method)   # bare structured (1 + x | g): default `sd(…, coef(·)) ~ 1` (ML; REML for Gaussian animal, relmat, spatial)
    Tables.istable(priors) && (priors = _table_priors_for_model(f, fam, data, priors))
    A, ids = _ainv_as_labelled_A(f, data, A, Ainv, ids)   # `Ainv` (precision) -> labelled covariance `A`
    _drm_entry_guard(f, fam, data; tree = tree, K = K, A = A, coords = coords)   # #1027 #1022 #1010
    A = _resolve_relatedness_labels(f, data, A, ids; coords = coords)   # #957: match `A` by label
    coords = _resolve_coords_labels(f, data, coords, ids)   # #957: match `coords` by site label
    mkind = _gaussian_marginal(marginal)
    laplace = mkind === :Laplace
    aghq = mkind === :AGHQ
    (laplace || aghq) && _gaussian_laplace_validate(f, fam, data, algorithm, method, penalty,
                                          phylo_coupled, sparse, impute, missing;
                                          requested = laplace ? "Laplace" : "AGHQ")
    algorithm in (:auto, :gls, :lbfgs, :em, :sparse, :sparse_lbfgs) ||
        throw(ArgumentError("drm: `algorithm` must be one of :auto, :gls, :lbfgs, :em, :sparse, :sparse_lbfgs (got :$algorithm)"))
    method in (:ML, :REML) ||
        throw(ArgumentError("drm: `method` must be :ML (default) or :REML (got :$method)"))
    ctl_scope = _active_control_scope()
    if ctl_scope !== nothing && ctl_scope.control.optimizer !== :default
        method === :ML || throw(ArgumentError("drm: `control.optimizer` is supported for Gaussian ML primary fits only; REML is not qualified"))
        (algorithm === :auto && !laplace && !aghq && impute === nothing &&
         missing === nothing && penalty === nothing && sparse === nothing &&
         !profile_ci && !phylo_coupled) ||
            throw(ArgumentError("drm: `control.optimizer` requires the ordinary Gaussian ML route (`algorithm = :auto`, no alternate integration, imputation or profiling)"))
    end
    # #1219 / #1508: `maxit` / `start` / `multi_start` with a random intercept are honoured by
    # the ordinary `(1 | g)` fitter only; a keyword that selects another fitter is refused here.
    # `priors` change the objective, and the fields are not tested with them, so they refuse too.
    _ctl_require_default_route(fam, algorithm === :auto && !laplace && !aghq &&
        impute === nothing && missing === nothing && penalty === nothing && sparse === nothing &&
        !profile_ci && !phylo_coupled && priors === nothing,
        "`algorithm`, `marginal`, `sparse`, `penalty`, `impute`, `missing`, `profile_ci`, `phylo_coupled` or `priors`")
    has_sd_prior = priors isa AbstractVector && any(p -> p isa SDGammaPrior, priors)
    has_residual_sd_prior = priors isa AbstractVector && any(p -> p isa ResidualSDGammaPrior, priors)
    has_correlation_prior = priors isa AbstractVector && any(p -> p isa CorrelationLKJPrior, priors)
    if priors !== nothing && (_has_joint_mi(f) || method !== :ML || penalty !== nothing || algorithm !== :auto || marginal !== :LA || profile_ci || phylo_coupled || sparse !== nothing || impute !== nothing || missing !== nothing)
        has_sd_prior && throw(ArgumentError("SD priors currently require ordinary Gaussian ML"))
        has_residual_sd_prior && throw(ArgumentError("residual_sd priors currently require ordinary Gaussian ML"))
        has_correlation_prior && throw(ArgumentError("random-effect correlation priors currently require ordinary Gaussian q=2 ML"))
        throw(ArgumentError("fixed-effect priors currently require ordinary fixed-effect Gaussian ML"))
    end
    if _has_joint_mi(f)
        return _fit_joint_formula(f, data; impute=impute,
            missing=missing === nothing ? miss_control() : missing,
            g_tol=g_tol, method=method, algorithm=algorithm, K=K, A=A,
            tree=tree, coords=coords, profile_ci=profile_ci,
            phylo_coupled=phylo_coupled, penalty=penalty, sparse=sparse)
    end
    if impute !== nothing || missing !== nothing
        # a `miss_control` without `impute` was resolved by `_univariate_response_policy`
        throw(ArgumentError(
            "drm: `impute` and `missing` controls currently require an additive mi(x) joint-model formula; " *
            "they are not ignored on other routes"))
    end
    priors === nothing || _reject_sd_missing_predictors(f, data, priors)
    original_rows = priors === nothing ? 0 : length(_table_column(data, f.response))
    data = _drop_missing_predictor_rows(f, data)   # #1089: R's na.omit, with a count
    priors !== nothing && length(_table_column(data, f.response)) != original_rows &&
        throw(ArgumentError("fixed-effect priors currently require complete predictors"))
    rhs = Dict(f.forms)
    has_correlation_prior && !all(p -> p.dpar === :mu, filter(p -> p isa CorrelationLKJPrior, priors)) &&
        throw(ArgumentError("a univariate Gaussian random-effect fit accepts only dpar=mu correlation priors"))
    # `allow_phylo_slope = true`: the Gaussian mean is the one route that fits
    # `phylo(1 + x | g)` (#620, two independent phylogenetic fields); the slope
    # variable comes back in the fifth slot and is routed below.
    # Slope-only structured `animal/relmat/spatial(0 + x | g)` is admitted only when an
    # `sd(g, <that level>) ~ …` target exists; the slope returns in the 7th slot and is
    # routed (or refused) in the sd() block below, never fitted as an intercept.
    allow_sd_structured_slope = any(item.target.level in (:animal, :relmat, :spatial)
                                    for item in _sd_target_parts(f))
    # Independent two-field `animal|relmat(1 + x | g)` with two coefficient-specific
    # `sd(g, <level>, coef(·)) ~ …` targets is admitted only with those targets.
    # The labelled `animal|relmat(1 + x | p | g)` form adds a free correlation.
    q2_kind = nothing
    q2_labelled = false
    for kind_q2 in (:animal, :relmat, :phylo, :spatial)
        blk_q2 = _animal_intercept_slope(rhs[:mu]; kind = _q2_marker(kind_q2),
                                         allow_label = true)
        blk_q2 !== nothing &&
            any(item.target.level === _q2_target_level(kind_q2) for item in _sd_target_parts(f)) &&
            (q2_kind = kind_q2; q2_labelled = blk_q2.label !== nothing)
    end
    fixed_mu, re, metav, structured, structured_slope, temporal_term, structured_sd_slope =
        _split_ranef(rhs[:mu]; allow_phylo_slope = true, allow_temporal = true,
                     allow_animal_slope = allow_sd_structured_slope,
                     allow_animal_intercept_slope = q2_kind === :animal,
                     allow_relmat_intercept_slope = q2_kind === :relmat,
                     allow_labelled_intercept_slope = q2_labelled,
                     allow_relmat_slope = allow_sd_structured_slope,
                     allow_spatial_slope = allow_sd_structured_slope,
                     allow_spatial_intercept_slope = q2_kind === :spatial,
                     unwrap_label = !_rhs_has_bar(rhs[:sigma]))   # (1|g), meta_V(v), relmat/animal/phylo/spatial(1|g), temporal(...)
    structured_sd_slope === nothing || temporal_term === nothing ||
        throw(ArgumentError("drm: a structured slope-only effect cannot be combined with `temporal(...)`."))
    fixed_sigma, sigma_re, sigma_meta, structured_sigma = _split_ranef(rhs[:sigma])  # (1|g)→GHQ; structured_sigma = phylo(1|g) on σ
    prior_re_kind(term) = try
        first(_re_kind(term))
    catch err
        err isa InterruptException && rethrow()   # a Ctrl-C must stop the call (#1705)
        :unsupported
    end
    prior_ri = priors !== nothing && length(re) == 1 && prior_re_kind(first(re)[1]) === :intercept
    prior_two_ri = priors !== nothing && length(re) == 2 && all(r -> prior_re_kind(r[1]) === :intercept, re) && length(unique(last.(re))) == 2
    prior_q2 = has_correlation_prior && length(re) == 1 && prior_re_kind(first(re)[1]) === :corr
    prior_phylo_lss = priors !== nothing && !has_sd_prior &&
        priors isa AbstractVector && all(p -> p isa FixedPrior && p.kind === :normal, priors) &&
        isempty(re) && isempty(sigma_re) && metav === nothing && sigma_meta === nothing &&
        structured !== nothing && structured[1] === :phylo && structured_sigma === nothing &&
        _collect_structured(rhs[:mu]) == [structured] && length(f.forms) == 3 &&
        temporal_term === nothing && structured_slope === nothing && structured_sd_slope === nothing &&
        isempty(_sd_parts(f)) && length(_sdphylo_parts(f)) == 1 &&
        first(only(_sdphylo_parts(f))) === structured[2]
    if priors !== nothing && !prior_phylo_lss && !((isempty(re) || prior_ri || prior_two_ri || prior_q2) && isempty(sigma_re) && metav === nothing && structured === nothing && structured_sigma === nothing && temporal_term === nothing && structured_slope === nothing && structured_sd_slope === nothing && isempty(_sd_parts(f)) && isempty(_sdphylo_parts(f)))
        if has_sd_prior
            throw(ArgumentError("SD priors currently support at most two distinct iid mean random intercepts without other random or structured effects or SD submodels"))
        end
        has_correlation_prior && throw(ArgumentError("random-effect correlation priors currently support one ordinary Gaussian q=2 mean block and no other random or structured effects"))
        throw(ArgumentError("fixed-effect priors currently support at most two distinct iid mean random intercepts and no other random or structured effects"))
    end
    if has_sd_prior && any(ismissing, _table_column(data, f.response))
        throw(ArgumentError("SD priors require complete responses"))
    end
    if priors !== nothing && !_complete_response(_table_column(data, f.response))
        has_sd_prior && throw(ArgumentError("SD priors currently require complete responses"))
        throw(ArgumentError("fixed-effect priors currently require complete responses"))
    end
    _require_profile_ci_used(profile_ci, structured_sigma)   # #1010
    # Penalized MAP (A4c). Validated here, once, so that a `penalty` handed to a
    # route that cannot honour it ERRORS instead of being silently dropped —
    # a dropped penalty would return an ML fit wearing a MAP label.
    if penalty !== nothing
        penalty isa PhyloPenalty ||
            throw(ArgumentError("drm: `penalty` must be a `drm_phylo_penalty(...)` specification (got $(typeof(penalty)))"))
        _has_phylo = (structured !== nothing && structured[1] === :phylo) ||
                     (structured_sigma !== nothing && structured_sigma[1] === :phylo)
        _has_phylo ||
            throw(ArgumentError("drm: `penalty` requires a phylogenetic term in the model " *
                                "(a `phylo(1 | g)` marker on `mu` and/or `sigma`)."))
        method === :REML &&
            throw(ArgumentError("drm: `penalty` and `method = :REML` cannot be combined — a penalized " *
                                "fit is a maximum-a-posteriori (MAP) estimator and REML is a " *
                                "restricted-likelihood estimator. Use `method = :ML` (the default)."))
    end
    # #1089: a `(… | g)` random effect or `meta_V(...)` with no structured,
    # temporal or sd() term has no observed-rows path, so rows with a missing
    # response are dropped here, before the design and its schema are built.
    if temporal_term === nothing && structured === nothing && structured_sigma === nothing &&
       isempty(_sdphylo_parts(f)) && isempty(_sd_parts(f)) &&
       !(isempty(re) && isempty(sigma_re) && metav === nothing)
        data = _drop_missing_response_rows(f, data)
    end
    # `schema_cache`/`schema_key`: caches the TRAINING schema (factor
    # contrasts/levels) per parameter so `predict`/`predict_parameters` on
    # `newdata` reuse it (issue #609 item 1) instead of rebuilding contrasts
    # from whatever rows `newdata` happens to contain.
    y, Xμ, nmμ = _design(f.response, fixed_mu, data; schema_cache = f.schema_cache, schema_key = :mu)
    _, Xσ, nmσ = _design(f.response, fixed_sigma, data; schema_cache = f.schema_cache, schema_key = :sigma)
    # #1626: no route estimates anything useful here (a crash, or sigma silently fixed at 1).
    size(Xσ, 2) == 0 &&
        throw(ArgumentError(
            "drm: the `sigma` formula has no fixed effects (`sigma ~ 0`), which would fix sigma at 1; " *
            "use `sigma ~ 1` for a constant scale or add predictors (e.g. `sigma ~ 0 + x`)."))
    response_observed = _observed_response_mask(y)
    # #1110, on the rows that stay in the fit: a predictor may vary only on dropped rows.
    _check_fixed_design_rank((:mu, Xμ[response_observed, :], nmμ),
                             (:sigma, Xσ[response_observed, :], nmσ))
    has_missing_response = !all(response_observed)
    if priors !== nothing
        has_missing_response && throw(ArgumentError(has_sd_prior ? "SD priors currently require complete responses" : "fixed-effect priors currently require complete responses"))
        all(==(1), _ctl_weights(length(y))) || throw(ArgumentError(has_correlation_prior ? "random-effect correlation priors currently require unit weights" : "fixed-effect priors currently require unit weights"))
        rank(Xμ) == size(Xμ, 2) && rank(Xσ) == size(Xσ, 2) || throw(ArgumentError(has_sd_prior ? "SD priors require full-rank design matrices" : "fixed-effect priors require full-rank design matrices"))
        names = [:mu => nmμ, :sigma => nmσ]
        intercepts = Dict(:mu => _fixed_intercept_index(f, :mu, fixed_mu, nmμ), :sigma => _fixed_intercept_index(f, :sigma, fixed_sigma, nmσ))
        priors isa AbstractVector && all(p -> p isa Union{FixedPrior,SDGammaPrior,ResidualSDGammaPrior,CorrelationLKJPrior}, priors) || throw(ArgumentError("priors must be created by drm_priors"))
        fixed = FixedPrior[p for p in priors if p isa FixedPrior]
        rows = _resolve_fixed_priors(fixed, names, intercepts)
        residual_row = _resolve_residual_sd_prior(priors, names)
        residual_row === nothing || !any(r -> r.index == residual_row.index, rows) ||
            throw(ArgumentError("residual_sd prior overlaps a fixed-effect prior on sigma:(Intercept)"))
        residual_row === nothing || push!(rows, residual_row)
        if prior_phylo_lss
            fit = _drm_gaussian_lss_phylo(f, fam, _sdphylo_parts(f), re, structured,
                structured_sigma, sigma_re, metav, has_missing_response, y, Xμ, Xσ,
                nmμ, nmσ, data, tree, g_tol, method, penalty; algorithm, sparse, prior_rows=rows)
            return _withformula(fit, f)
        end
        if prior_two_ri
            groups = last.(re)
            sdrows = _resolve_sd_priors(priors, groups, length(nmμ) + length(nmσ) + 1)
            comps = map(groups) do grp
                gidx, G = _group_index(getproperty(data, grp); col=grp)
                (ones(length(y)), gidx, G, String(grp))
            end
            comps[1][2] == comps[2][2] && throw(ArgumentError("two random-intercept groups have identical partitions and their SDs cannot be identified separately"))
            fit = _fit_multi_ranef_gaussian(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol;
                                            prior_rows=rows, sd_priors=sdrows, prior_specs=priors)
            return _withformula(fit, f)
        end
        if prior_q2
            corrrows = filter(r -> hasproperty(r, :class) && r.class === :random_effect_correlation,
                _resolve_priors_native(f, fam; data=data, priors=priors))
            length(corrrows) == 1 || throw(ArgumentError("random-effect correlation prior did not resolve to one Gaussian q=2 block"))
            (_, grp) = only(re); (_, var) = _re_kind(first(re)[1])
            gidx, G = _group_index(getproperty(data, grp); col=grp)
            _require_finite_data_column(data, var)
            xs = Float64.(getproperty(data, var))
            all(isfinite, y) && all(isfinite, Xμ) && all(isfinite, Xσ) && all(isfinite, xs) ||
                throw(ArgumentError("random-effect correlation priors require finite responses and predictors"))
            fit = _fit_correlated_ranef_gaussian(fam, y, Xμ, Xσ, gidx, G, xs,
                nmμ, nmσ, grp, g_tol; prior_rows=rows,
                correlation_row=only(corrrows))
            # The fitter returns the penalized objective. Subtracting the
            # explicit prior terms preserves the raw data objective for metadata.
            data_nll(θ) = fit.nll(θ) - _fixed_prior_value(rows, θ) -
                _random_effect_correlation_prior_value(only(corrrows), θ)
            fit = _with_random_effect_correlation_prior(fit, priors, rows,
                only(corrrows), data_nll)
            return _withformula(fit, f)
        end
        sdrow = _resolve_sd_prior(priors, prior_ri ? only(re)[2] : nothing, length(nmμ) + length(nmσ) + 1)
        if prior_ri
            (_, grp) = only(re)
            gidx, G = _group_index(getproperty(data, grp); col=grp)
            return _withformula(_fit_ranef_gaussian(fam, y, Xμ, Xσ, gidx, G, ones(length(y)), nmμ, nmσ, grp, g_tol; prior_rows=rows, sd_prior=sdrow, sd_specs=sdrow === nothing ? nothing : priors), f)
        end
        return _withformula(_fit_fixed_gaussian(fam, y, Xμ, Xσ, nmμ, nmσ, g_tol; prior_rows=rows), f)
    end
    all_structured = _collect_structured(rhs[:mu])
    # D-310 temporal(1 | id, time, ar1|ou): dispatched FIRST, before every route
    # that could otherwise claim (and silently mis-fit) the formula. The router
    # refuses everything outside the wave-1 / wave-2 scope by name (src/temporal.jl);
    # wave 2 admits the paired `phylo(1 | species)` stable intercept (needs `tree`).
    if temporal_term !== nothing
        return _withformula(_drm_gaussian_temporal(f, fam, temporal_term, re, metav, structured,
            sigma_re, structured_sigma, y, Xμ, Xσ, nmμ, nmσ, data; method = method,
            algorithm = algorithm, penalty = penalty, phylo_coupled = phylo_coupled,
            sparse = sparse, has_missing_response = has_missing_response, g_tol = g_tol,
            structured_slope = structured_slope, tree = tree), f)
    end
    # #951: a sparse solver request on a model with no structured term anywhere
    # (mean marker, sigma marker, `sd(g, phylogenetic)`, temporal) would be accepted
    # with no effect on every remaining cell (fixed effects, meta_V, ordinary
    # `(… | g)` effects on the mean or on sigma, iid `sd(g) ~ …`). Refuse it here,
    # above those routes. `:gls` / `:lbfgs` stay the documented aliases for the
    # default fitters.
    # The multi-component sd() route (several iid sd() parts, or an iid part beside
    # a mean marker) DOES read `algorithm` / `sparse`: its router logs why a sparse
    # request falls back to dense (#563 S7b.4), so it is exempt. The single iid
    # `sd(g) ~ …` route does not read them.
    _sdp_here = _sd_parts(f)
    _multi_sd = !isempty(_sdp_here) &&
        !(structured === nothing && length(re) == 1 && length(_sdp_here) == 1)
    if (algorithm === :sparse || sparse === true) && isempty(all_structured) &&
       structured_sigma === nothing && isempty(_sdphylo_parts(f)) && !_multi_sd
        throw(ArgumentError("drm: `" * (algorithm === :sparse ? "algorithm = :sparse" : "sparse = true") *
            "` selects a sparse structured-Gaussian solver, but this model has no structured " *
            "term (`phylo`, `relmat`, `animal`, `spatial` or `sd(…, phylogenetic)`), so it would " *
            "have no effect. Use the default `algorithm = :auto`."))
    end
    # #620 two-SD phylogenetic random slope `phylo(1 + x | g)` on the Gaussian
    # mean: validate HERE, above every route that can return, so no other
    # engine ever receives this formula and quietly fits the intercept-only
    # `phylo(1 | g)` model instead. The fit itself is dispatched further down,
    # once the routes that do not apply have been passed.
    # `phylo(1 + x | g)` WITH coefficient-specific sd() targets is the q2 SD route,
    # validated in `_drm_gaussian_structured_q2_sd`; the checks below guard the
    # plain two-SD route (#620) and its sd()-free cell.
    if structured_slope !== nothing && q2_kind !== :phylo
        kind, slope_grp = structured
        kind === :phylo || error("drm: internal — structured_slope set for a non-phylo marker")
        _slope_term = "phylo(1 + $(structured_slope) | $(slope_grp))"
        length(all_structured) == 1 ||
            throw(ArgumentError("drm: `$(_slope_term)` must be the only structured marker on " *
                "the mean (got $(length(all_structured)): $(all_structured))"))
        (isempty(re) && isempty(sigma_re) && metav === nothing) ||
            throw(ArgumentError("drm: `$(_slope_term)` cannot be combined with an ordinary " *
                "`(… | g)` random effect, a random effect on `sigma`, or `meta_V(...)` — the " *
                "two-SD phylogenetic slope route takes fixed-effect `sigma` predictors only " *
                "(drmTMB's cell is `sigma ~ 1` / fixed effects too)"))
        structured_sigma === nothing ||
            throw(ArgumentError("drm: `$(_slope_term)` cannot be combined with a structured " *
                "random effect on `sigma` — the σ-phylo location-scale route below is written " *
                "for an intercept-only `phylo(1 | g)` mean field and would drop the slope"))
        (isempty(_sdphylo_parts(f)) && isempty(_sd_parts(f))) ||
            throw(ArgumentError("drm: `$(_slope_term)` cannot be combined with an `sd(…) ~ …` " *
                "location-scale-scale submodel — those routes are written for an intercept-only " *
                "`phylo(1 | g)` mean field and would drop the slope"))
        algorithm === :auto || (method === :REML && algorithm === :lbfgs) ||
            throw(ArgumentError("drm: `algorithm = :$(algorithm)` is not implemented for " *
                "`$(_slope_term)`; the two-SD phylogenetic slope route is the dense closed-form " *
                "marginal only (use `algorithm = :auto`)"))
        penalty === nothing ||
            throw(ArgumentError("drm: `penalty` is not wired for `$(_slope_term)` (the two-SD " *
                "phylogenetic slope route); use `phylo(1 | $(slope_grp))` for a penalized fit"))
        has_missing_response &&
            throw(ArgumentError("drm: missing Gaussian responses are not supported on the " *
                "`$(_slope_term)` route yet; drop the missing-response rows before calling " *
                "`drm` (`drm_listwise`), or use `phylo(1 | $(slope_grp))`"))
        tree === nothing && error("$(_slope_term) needs `tree = …`")
    end
    # Location–scale–scale (#544): `sd(g) ~ …` — dispatch before every other route
    # so an unsupported combination ERRORS instead of silently dropping the sd()
    # part (the issue-#2 silent-drop class).
    sdpp = _sdphylo_parts(f)
    sdp = _sd_parts(f)
    if !isempty(sdpp) || !isempty(sdp)
        # Sigma-side SD targets (`sd(g, sigma) ~ …`): dense-Laplace engine for a
        # sigma random effect (alone or beside a mean intercept) and for animal /
        # relmat structured sigma intercepts. Dispatched before the shared refusals
        # below, which forbid every sigma random effect on the mean-SD routes.
        if any(item -> item.target.dpar === :sigma, _sd_target_parts(f))
            return _withformula(_drm_gaussian_sigma_sd_laplace(f, fam, sdp, sdpp, re,
                structured, structured_sigma, sigma_re, metav, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, K, A, coords, g_tol, method, algorithm;
                tree = tree), f)
        end
        # Shared refusals for every sd() route (single or multi component).
        length(sdpp) ≤ 1 ||
            throw(ArgumentError("drm: one `sd(group, phylogenetic) ~ …` formula per model."))
        structured_sigma === nothing ||
            throw(ArgumentError("drm: sd() submodels with a σ-phylo random effect are not " *
                "supported — the residual scale takes FIXED-effect predictors here."))
        metav === nothing ||
            throw(ArgumentError("drm: sd() submodels cannot be combined with `meta_V(...)`."))
        if !isempty(sigma_re)
            # mean `sd(g) ~ …` with a sigma random intercept (independent, or the labelled
            # correlated pair `(1 | p | g)`): the dense Laplace engine of `sd(g, sigma)`.
            return _withformula(_drm_gaussian_mean_sd_sigma_re(f, fam, sdp, sdpp, re,
                structured, structured_sigma, sigma_re, metav, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, K, A, coords, g_tol, method, algorithm, penalty), f)
        end
        penalty === nothing ||
            throw(ArgumentError("drm: `penalty` is not wired for sd() submodel routes."))
        # q3/q4 ordinary correlated block with per-coefficient sd() formulas.
        multi_corr = [_re_multi_corr_vars(rl) for (rl, _) in re]
        cc_split = _corr_crossed_split(re)
        if cc_split !== nothing
            return _withformula(_drm_gaussian_corr_crossed(f, fam, cc_split, re, sdpp, sdp,
                structured, structured_sigma, sigma_re, metav, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, g_tol, method, algorithm), f)
        end
        # q = 2 `(1 + x | g)` joins only when it carries `coef()` SD targets and stands
        # alone (native R admits one SD formula per coefficient); every other q2
        # shape keeps its existing route and refusals.
        q2_alone = length(re) == 1 && structured === nothing &&
            !isempty(_sd_target_parts(f))
        if any(v -> v !== nothing && (length(v) ≥ 2 || q2_alone), multi_corr)
            return _withformula(_drm_gaussian_ordinary_q34_sd(f, fam, sdpp, re, multi_corr,
                structured, structured_sigma, sigma_re, metav, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, g_tol, method, algorithm), f)
        end
        re_kinds_sd = [_re_kind(rl) for (rl, _) in re]
        if length(re) ≥ 2 && isempty(sdpp) && structured === nothing &&
           all(k -> k[1] in (:intercept, :slope), re_kinds_sd) &&
           any(k -> k[1] === :slope, re_kinds_sd)
            return _withformula(_drm_gaussian_indep_sd(f, fam, re, re_kinds_sd, sdpp,
                structured, structured_sigma, sigma_re, metav, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, g_tol, method, algorithm), f)
        end
        if q2_kind !== nothing
            return _withformula(_drm_gaussian_structured_q2_sd(f, fam, q2_kind, structured,
                re, sigma_re, metav, structured_sigma, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, K, A, coords, g_tol, method, algorithm;
                tree = tree), f)
        end
        if structured_sd_slope !== nothing
            isempty(sdpp) && length(sdp) == 1 && structured[1] in (:animal, :relmat, :spatial) ||
                throw(ArgumentError("drm: a structured slope-only effect `$(structured[1])(0 + $(structured_sd_slope) | $(structured[2]))` " *
                    "needs exactly one matching `sd($(structured[2]), $(structured[1])) ~ …` formula and no `sd_phylo`."))
            return _withformula(_drm_gaussian_structured_sd_slope(f, fam, structured,
                structured_sd_slope, re, sigma_re, metav, structured_sigma, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, K, A, coords, g_tol, method, algorithm), f)
        end
        # Gaussian structured INTERCEPT with its matching direct SD formula:
        # `animal|relmat(1 | g)` / `spatial(1 | g, coords)` + `sd(g, <level>) ~ …`,
        # exact dense ML, no ordinary or phylogenetic component. Every other
        # combination keeps its existing route (and refusals) below.
        if structured_sd_slope === nothing && isempty(sdpp) && length(sdp) == 1 &&
           structured !== nothing && structured[1] in (:animal, :relmat, :spatial) &&
           isempty(re) && only(_sd_target_parts(f)).target.level === structured[1]
            return _withformula(_drm_gaussian_structured_sd_slope(f, fam, structured,
                nothing, re, sigma_re, metav, structured_sigma, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, K, A, coords, g_tol, method, algorithm), f)
        end
        # The two verified single-component engines keep their exact routes
        # (#544 Woodbury with REML; #545 dense phylo); every COMBINATION —
        # several iid REs, iid + phylo, an RE without its own sd() part —
        # goes to the multi-component dense engine (#555).
        if isempty(sdpp) && structured === nothing && length(re) == 1 && length(sdp) == 1
            return _withformula(_drm_gaussian_lss(f, fam, sdp, re, re_kinds_sd, structured,
                structured_sigma, sigma_re, metav, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, g_tol, method), f)
        elseif isempty(sdp) && isempty(re) && structured !== nothing && length(sdpp) == 1
            return _withformula(_drm_gaussian_lss_phylo(f, fam, sdpp, re, structured,
                structured_sigma, sigma_re, metav, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, tree, g_tol, method, penalty;
                algorithm = algorithm, sparse = sparse), f)
        else
            # #563 S7b.4: forward algorithm/sparse so the multi-component sd()
            # router (D-206) can honour an explicit sparse request instead of
            # silently dropping it — the same forwarding the sibling
            # `_drm_gaussian_lss_phylo` call two lines above already does.
            return _withformula(_drm_gaussian_lss_multi(f, fam, sdp, sdpp, re, re_kinds_sd,
                structured, has_missing_response, y, Xμ, Xσ, nmμ, nmσ, data, tree, g_tol, method;
                algorithm = algorithm, sparse = sparse), f)
        end
    end
    # σ-phylo location-scale (B0–B2): a structured phylo marker on `sigma` routes to
    # the Gaussian location-scale Laplace engine (separate / coupled / asymmetric
    # blocks + boundary-aware profile CIs). The 4th `_split_ranef` value used to be
    # dropped, silently fitting `sigma ~ phylo(1|g)` as `sigma ~ 1` — the silent-drop
    # bug Ayumi found (issue #2). Now it errors-or-fits the real σ-phylo structure.
    if structured_sigma !== nothing
        sigma_kind, sigma_grp = structured_sigma
        if sigma_kind !== :phylo
            throw(ArgumentError("drm (Gaussian): `$(sigma_kind)(1 | $(sigma_grp))` on `sigma` is " *
                "not implemented in DRModels.jl yet (a known gap, #963); the only structured random " *
                "effect on `sigma` is `phylo(1 | g)`. Keep `$(sigma_kind)(1 | $(sigma_grp))` on the " *
                "mean and model `sigma` with fixed effects or an ordinary `(1 | $(sigma_grp))` " *
                "random effect."))
        end
        tree === nothing && error("phylo(1 | $(sigma_grp)) on sigma needs `tree = …`")
        phy = tree isa AbstractString ? augmented_phy(tree) : tree
        _warn_if_tree_not_unit_height(phy)
        labels_sigma = getproperty(data, sigma_grp)
        Q_sigma, gidx_sigma, G_sigma = _locscale_phylo_setup(phy, labels_sigma)

        # Missing-response handling for the σ-phylo route (Ayumi #2): drop missing/NaN-response
        # rows (observed-rows fit, like glmmTMB's na.action default) while KEEPING the full tree
        # (Q_sigma/G_sigma) so the σ-phylo latent structure is retained — a species whose every
        # row is missing simply stays in the prior with no likelihood term. This is the cell Ayumi
        # needs: σ-phylo (REML or ML) with missing responses. (Missing PREDICTORS remain a
        # listwise / future-FIML concern — `drm_listwise` drops them; modelling them is later.)
        if has_missing_response
            n_obs = count(response_observed)
            # Total estimated parameters for this route: mean fixed effects (pμ) +
            # scale fixed effects incl. the residual log-σ (pσ) + phylo variance
            # components (1 for the asymmetric σ-phylo route, 2 for the both-phylo
            # separate route). The phylo prior regularises the latent field, so an
            # under-determined fit does NOT crash — it silently returns a
            # meaningless over-parameterised result (positive logLik, negative
            # residual dof). Guard the FIXED-effect part on the full dof so that
            # never happens silently. (Coupled q=3 is not reached in this dispatch.)
            pμ = size(Xμ, 2); pσ = size(Xσ, 2)
            nvar = structured === nothing ? 1 : 2
            total_dof = pμ + pσ + nvar
            n_obs >= total_dof ||
                error("drm (Gaussian σ-phylo): only $(n_obs) observed responses for a model with " *
                      "$(total_dof) parameters ($(pμ) mean + $(pσ) scale + $(nvar) phylo variance) — " *
                      "too few to fit (residual dof would be $(n_obs - total_dof)). " *
                      "Use `drm_listwise` or supply more complete responses.")
            n_obs > total_dof ||
                @warn "drm (Gaussian σ-phylo): $(n_obs) observed responses equals the $(total_dof) model " *
                      "parameters (residual dof 0); the fit is saturated and inference is unreliable."
            _warn_dropped_response("drm: $(length(response_observed) - n_obs) of $(length(response_observed)) rows have a " *
                  "missing/NaN response and were dropped (σ-phylo observed-rows fit; the tree is kept in " *
                  "full). Use `drm_listwise` to preprocess explicitly to silence this.")
            y          = y[response_observed]
            Xμ         = Xμ[response_observed, :]
            Xσ         = Xσ[response_observed, :]
            gidx_sigma = gidx_sigma[response_observed]
        end

        # method = :REML integrates β_μ AND β_σ out jointly with the phylo effects in one
        # Laplace approximation — native drmTMB's restricted likelihood for a σ variance
        # component (Arc 2, `_glsp_joint_reml_fit`), on the asymmetric, separate and
        # coupled (`phylo_coupled = true`) blocks. This branch returns BEFORE the generic :REML validator
        # below, so capture it here and thread it to the engine. (REML across the phylo
        # RE structure is not comparable across mean structures — the aic/bic/lrtest guard
        # keys off estim_method; ML stays the default.)
        reml = method === :REML

        # Both-phylo path: mean also carries phylo on the SAME grouping.
        if structured !== nothing
            mu_kind, mu_grp = structured
            mu_kind === :phylo ||
                error("drm (Gaussian): σ-phylo with a non-phylo structured mean RE is not yet supported")
            mu_grp === sigma_grp ||
                error("drm (Gaussian): σ-phylo and μ-phylo must share the same grouping factor " *
                      "(got :$(mu_grp) vs :$(sigma_grp)); cross-grouping σ-phylo is planned for a later slice")
            # `structured` only captures the FIRST structured mean marker; guard against a
            # SECOND being silently dropped (e.g. mu ~ phylo(1|g) + animal(1|g) with σ-phylo).
            length(all_structured) == 1 ||
                error("drm (Gaussian): the both-phylo σ-phylo route supports a single structured " *
                      "mean component, got $(length(all_structured)). A second structured mean RE " *
                      "alongside σ-phylo is not yet supported.")
            (isempty(re) && isempty(sigma_re) && metav === nothing) ||
                error("drm (Gaussian): the both-phylo location-scale route requires no additional " *
                      "random effects beyond the phylo structured intercept on each axis")
            fit = _fit_gaussian_locscale_phylo(fam, y, Xμ, Xσ, gidx_sigma, G_sigma, Q_sigma,
                                               nmμ, nmσ, String(sigma_grp);
                                               coupled = phylo_coupled, asymmetric = false,
                                               se = true, profile_ci = profile_ci,
                                               reml = reml, g_tol = g_tol, penalty = penalty)
            return _withformula(fit, f)
        end

        # Asymmetric path: σ-phylo only, mean is fixed-effects.
        phylo_coupled &&
            error("drm (Gaussian): phylo_coupled=true requires matching phylo(1 | g) terms on mu and sigma")
        (isempty(re) && isempty(sigma_re) && metav === nothing) ||
            error("drm (Gaussian): the asymmetric σ-phylo route requires no additional " *
                  "random effects on the mean axis")
        fit = _fit_gaussian_locscale_phylo(fam, y, Xμ, Xσ, gidx_sigma, G_sigma, Q_sigma,
                                           nmμ, nmσ, String(sigma_grp);
                                           coupled = false, asymmetric = true,
                                           se = true, profile_ci = profile_ci,
                                           reml = reml, g_tol = g_tol, penalty = penalty)
        return _withformula(fit, f)
    end
    phylo_coupled &&
        throw(ArgumentError("drm: `phylo_coupled` is an internal bridge option for Gaussian mu+sigma phylo fits (ML or REML)"))
    # Labelled `(1 | p | g)` in BOTH mu and sigma (one term each, nothing else): REML is served
    # by `_fit_gaussian_musigma_corr_reml` at the dispatch below; the generic REML gate does not apply.
    reml_musigma_corr = method === :REML && length(re) == 1 && length(sigma_re) == 1 &&
        structured === nothing && metav === nothing && isempty(_collect_structured(rhs[:mu])) &&
        _gsl_re_label(re[1][1]) !== nothing && _gsl_re_label(sigma_re[1][1]) !== nothing
    if method === :REML && !reml_musigma_corr
        # REML (opt-in) is implemented for (a) the fixed-effect univariate
        # Gaussian location–scale cell and (b) a single mean random intercept
        # `(1 | g)` on the Woodbury spine (#439), plus the shapes (c)-(g) below
        # (including `meta_V(v)` with ordinary `(1 | g)` intercepts, (g)), and one ordinary sigma
        # intercept with a fixed-effect mean, (h). Other σ-RE shapes,
        # structured / phylo + meta, and non-Gaussian REML stay rejected.
        # The bivariate q=4 path has its own REML gate.
        # `_re_kind` stops at q = 2; a q = 3, 4 correlated block `(1 + x + z | g)` is classified here.
        _kind_reml(rl) = (mc = _re_multi_corr_vars(rl); mc !== nothing && length(mc) ≥ 2) ?
                         :multicorr : _re_kind(rl)[1]
        ordinary_mean_intercept = length(re) == 1 &&
            _kind_reml(re[1][1]) === :intercept &&
            isempty(sigma_re) && structured === nothing && metav === nothing &&
            length(_collect_structured(rhs[:mu])) == 0
        # Missing responses: a single structured mean term with nothing else random is
        # fitted on its observed rows (the `has_missing_response` block below), so its
        # REML objective is the hand-dropped one; the shapes admitted by the gates (c)
        # and (e) then also admit a masked response.
        miss_obs = has_missing_response && structured !== nothing && structured_slope === nothing &&
            length(all_structured) == 1 && isempty(re) && isempty(sigma_re) && metav === nothing
        # (c) #624 item (c): the Gaussian MEAN-ONLY `phylo(1 | species)` cell with an
        # intercept-only `sigma`. Its objective is the SAME Patterson–Thompson
        # restriction the sd()/Woodbury routes use — `nll_REML = nll_ML +
        # 0.5·logdet(Xμ′V⁻¹Xμ) − 0.5·pμ·log(2π)` — evaluated on the sparse
        # location-only spine (`_loconly_reml_components`, src/location_only.jl),
        # where β_μ is profiled out EXACTLY by GLS so the restriction is exact, not
        # an approximation. This admission is scoped to EXACTLY the shape the sparse
        # route serves: one phylo structured mean intercept, no slope, no other
        # random effect on either axis, no `meta_V()`, a constant residual scale, no
        # missing responses, and an `algorithm` that reaches
        # `_fit_structured_gaussian_sparse_lbfgs`. The DENSE structured fallback
        # (`_fit_structured_gaussian`), the conjugate-EM variant (`algorithm = :em`)
        # and `relmat` / `animal` / `spatial` have NO REML objective and stay refused
        # — admitting them here would relabel an ML fit as REML, the one failure a
        # user cannot detect. (`penalty` is already refused with `:REML` above.)
        phylo_mean_only = structured !== nothing && structured[1] === :phylo &&
            structured_slope === nothing && length(all_structured) == 1 &&
            isempty(re) && isempty(sigma_re) && metav === nothing &&
            _is_intercept_design(Xσ) && (!has_missing_response || miss_obs) &&
            algorithm in (:auto, :sparse_lbfgs)
        # (d) a single correlated Gaussian mean random slope `(1 + x | g)` with no sigma RE
        # (`_fit_correlated_ranef_gaussian(; reml = true)`, ML path unchanged).
        corr_mean_slope = length(re) == 1 && _kind_reml(re[1][1]) === :corr &&
            isempty(sigma_re) && structured === nothing && metav === nothing &&
            length(_collect_structured(rhs[:mu])) == 0
        # (e) Gaussian-linear mean random effects with fixed effects on sigma, where the
        # restriction `½ logdet(Xμ′V⁻¹Xμ) − ½ pμ log(2π)` is exact (R drmTMB puts β_μ in TMB's
        # random block with a flat prior, so its Laplace step is exact too). Each shape below
        # has a ML fitter that already agrees with R, and the REML term rides on that fitter:
        #   slope only `(0 + x | g)`; several independent scalar terms `(1 | g) + (0 + x | h)`;
        #   one `relmat(1 | g)` / `animal(1 | g)`; one `phylo(1 + x | g)` (two SDs).
        # No sigma random effect or missing response (untested); `meta_V` has its own cells in (g). A sigma predictor is
        # checked against a dense calculation of the restricted likelihood (test/test_aireml_general.jl).
        reml_gauss_ok = isempty(sigma_re) && metav === nothing && (!has_missing_response || miss_obs)
        re_kinds_reml = [_kind_reml(rl) for (rl, _) in re]
        reml_scalar_slope = reml_gauss_ok && length(re) == 1 && re_kinds_reml[1] === :slope &&
            structured === nothing && length(_collect_structured(rhs[:mu])) == 0
        reml_multi_scalar = reml_gauss_ok && length(re) >= 2 &&
            all(k -> k in (:intercept, :slope), re_kinds_reml) &&
            structured === nothing && length(_collect_structured(rhs[:mu])) == 0
        reml_dense_structured = reml_gauss_ok && structured !== nothing &&
            (structured[1] in (:relmat, :animal, :spatial) ||
             (structured[1] === :phylo && algorithm in (:auto, :gls, :lbfgs))) &&
            structured_slope === nothing && length(all_structured) == 1 && isempty(re)
        reml_phylo_slope = reml_gauss_ok && structured !== nothing && structured[1] === :phylo &&
            structured_slope !== nothing && length(all_structured) == 1 && isempty(re)
        # (f) one correlated block `(1 + x [+ z [+ w]] | g)` of q = 2..4 coefficients, alone (q = 3, 4 here; q = 2
        # is (d)) or beside random intercepts on OTHER groupings `(1 | h)`: exact dense / per-group
        # marginals whose ML fits agree with R, with the restriction riding on them. No `sd()`
        # formula (those are refused in the routers with their own message).
        reml_corr_multi = reml_gauss_ok && length(re) == 1 && re_kinds_reml[1] === :multicorr &&
            structured === nothing && length(_collect_structured(rhs[:mu])) == 0
        reml_corr_crossed = reml_gauss_ok && structured === nothing &&
            length(_collect_structured(rhs[:mu])) == 0 && _corr_crossed_split(re) !== nothing
        # (g) `meta_V(v)` alone, with ordinary mean intercepts `(1 | g)`, or with structured
        # intercepts: `_fit_meta_gaussian[_re](; reml = true)`, restriction
        # ½ logdet(Xμ′Ω⁻¹Xμ) − ½ pμ log(2π) on the exact marginal N(Xβ, Ω).
        reml_meta = metav !== nothing && isempty(sigma_re) && !has_missing_response &&
            structured_slope === nothing && all(k -> k === :intercept, re_kinds_reml)
        # (h) one structured intercept with ordinary scalar terms, and two structured intercepts with
        # `sigma ~ 1` (that fitter has one residual SD).
        reml_structured_plus = reml_gauss_ok && structured !== nothing && structured_slope === nothing &&
            length(all_structured) == 1 && !isempty(re) && all(k -> k in (:intercept, :slope), re_kinds_reml)
        reml_two_structured = reml_gauss_ok && length(all_structured) == 2 && isempty(re) &&
            structured_slope === nothing && _is_intercept_design(Xσ) && algorithm in (:auto, :gls, :lbfgs)
        # (i) #2180: ONE ordinary random intercept on sigma, `sigma ~ … + (1 | g)`, with a fixed-effect
        # mean. drmTMB moves beta_mu and beta_sigma into TMB's random block and reports one Laplace
        # approximation over (u, beta_mu, beta_sigma); `_fit_sigma_ranef_gaussian_reml` computes that
        # restricted objective. No mean random effect, label, structured term, meta_V, temporal term or
        # missing response; sigma slopes, two sigma terms and `sd(g, sigma) ~ …` stay refused.
        reml_sigma_only = isempty(re) && length(sigma_re) == 1 &&
            _kind_reml(sigma_re[1][1]) === :intercept && _gsl_re_label(sigma_re[1][1]) === nothing &&
            structured === nothing && structured_sigma === nothing && metav === nothing &&
            sigma_meta === nothing && temporal_term === nothing && isempty(all_structured) &&
            length(_collect_structured(rhs[:mu])) == 0 && !has_missing_response
        (ordinary_mean_intercept || corr_mean_slope || phylo_mean_only ||
         reml_scalar_slope || reml_multi_scalar || reml_dense_structured || reml_phylo_slope ||
         reml_corr_multi || reml_corr_crossed || reml_meta || reml_structured_plus || reml_two_structured ||
         reml_sigma_only ||
         (isempty(re) && isempty(sigma_re) && structured === nothing &&
          metav === nothing && length(_collect_structured(rhs[:mu])) == 0)) ||
            throw(ArgumentError("drm: method = :REML is not implemented for this model on the " *
                "univariate Gaussian route. It is available for fixed effects only, and for random effects on " *
                "the mean with fixed effects on `sigma`: `(1 | g)`, `(0 + x | g)`, correlated blocks, several " *
                "terms, phylo / relmat / animal / spatial terms alone, the first three beside ordinary ones, two structured " *
                "intercepts with `sigma ~ 1`, and `meta_V(v)` with random intercepts; for every sd() LSS route; and for " *
                "the bivariate structured routes (q=2 and q=4). Not available: a random " *
                "effect on `sigma` (except one ordinary intercept with a fixed-effect mean, the labelled pair `(1 | p | g)` in both mu and sigma, and `phylo` " *
                "on `sigma`) and most models with missing responses. Use method = :ML (the default) for this " *
                "model."))
    end
    # Gaussian two-SD phylogenetic random intercept + slope (#620): drmTMB's
    # `phylo(1 + x | species, tree = tree)` on `mu` — two INDEPENDENT fields
    # a ~ N(0, σₐ² C), b ~ N(0, σ_b² C) on the same tree correlation C, no
    # intercept–slope correlation (drmTMB `src/drmTMB.cpp` `model_type == 1`,
    # `has_phylo_mu` with q = 2 and both dpars on mu, so `has_cross_dpar_phylo`
    # is false: per-field `exp(-2 log_sd_k) uₖᵀ Q uₖ`, no cross term).
    # Every REFUSAL for this shape was already raised above, next to
    # `_split_ranef`, so that the sd()-submodel and σ-phylo routes — which
    # return BEFORE this point and are written for the intercept-only cell —
    # cannot silently fit `phylo(1 | g)` in place of what the formula says
    # (the #620 silent-drop class).
    if structured_slope !== nothing
        _, grp = structured
        phy = tree isa AbstractString ? augmented_phy(tree) : tree
        _warn_if_tree_not_unit_height(phy)
        # Rows → tree leaves BY NAME / tip index (#482), never by first-seen order.
        gidx_phy = _phylo_mean_leaf_index(phy, getproperty(data, grp))
        Cphy = _phylo_correlation(phy)
        _require_finite_data_column(data, structured_slope)
        xs = Float64.(getproperty(data, structured_slope))
        return _withformula(_fit_phylo_slope_gaussian(fam, y, Xμ, Xσ, gidx_phy, phy.n_leaves,
            Cphy, xs, nmμ, nmσ, grp, structured_slope, g_tol; reml = method === :REML), f)
    end
    if algorithm in (:em, :sparse_lbfgs)
        # The all-node sparse routes fit only the supported cell: a single
        # structured (phylo) mean random effect with a constant residual scale.
        # Reject anything else with a clear, specific error.
        (structured !== nothing && structured[1] === :phylo) ||
            throw(ArgumentError("drm: algorithm = :$algorithm is implemented only for the Gaussian " *
                "phylogenetic-mean cell — a single `phylo(1 | g)` structured mean random " *
                "effect with a tree. Use algorithm = :auto for any other structure."))
        (isempty(sigma_re) && _is_intercept_design(Xσ)) ||
            throw(ArgumentError("drm: algorithm = :$algorithm requires a CONSTANT residual scale " *
                "(`sigma ~ 1` and no random effect on sigma)."))
        isempty(re) && metav === nothing ||
            throw(ArgumentError("drm: algorithm = :$algorithm supports exactly one structured mean " *
                "random effect (no additional `(1 | g)` / meta_V terms)."))
    end
    if has_missing_response
        # The phylo-MEAN cell accepts masked responses by fitting the observed
        # rows against the FULL tree, matching drmTMB's
        # `miss_control(response = "include")` semantics. This is measured, not
        # assumed (D-179 #2, 2026-08-27): native drmTMB's own include and drop
        # fits on this cell are byte-identical — with rows conditionally
        # independent given the latent field, a missing Gaussian response
        # integrates out of its own likelihood factor entirely, so no
        # missing-response likelihood exists to derive. The subset-tolerant
        # leaf matching (#482) keeps a fully-masked species in the phylo prior
        # with no likelihood term, exactly like the σ-phylo route above. The
        # dense structured fallback (non-constant sigma design) and
        # relmat/animal/spatial match rows to levels POSITIONALLY (#482's trap),
        # so they take `obs_rows_cell` below, which rebuilds the level order.
        # Other shapes still refuse below. (`(1|g)` and `meta_V` without a structured term
        # never get here: their missing-response rows were dropped before the
        # design was built, #1089.)
        phylo_mean_cell = structured !== nothing && structured[1] === :phylo &&
            length(all_structured) == 1 && isempty(re) && isempty(sigma_re) &&
            metav === nothing && _is_intercept_design(Xσ) &&
            algorithm in (:auto, :em, :sparse, :sparse_lbfgs)
        # The same observed-rows fit for ONE relmat / animal / spatial term (and the
        # dense phylo fallback, i.e. a non-constant sigma design), with nothing else
        # random. Rows with a missing response are dropped, then the relatedness
        # matrix (or the site coordinates) is re-indexed to the levels that remain,
        # IN THE ORDER the observed rows first show them: the fitters match rows to
        # levels by position (#482), so that order must be rebuilt, not assumed.
        # A level whose rows are all missing stays out of the likelihood; taking the
        # sub-matrix of the COVARIANCE `K`/`A` (a precision `Ainv` was inverted to
        # `A` at entry) is the exact marginal over the observed levels. This is
        # drmTMB's own default (`miss_control(response = "drop")`: na.omit, then the
        # unobserved levels leave the model). A phylo term keeps matching tips by
        # name against the full tree, so it needs no re-indexing.
        obs_rows_cell = !phylo_mean_cell && structured !== nothing &&
            length(all_structured) == 1 && isempty(re) && isempty(sigma_re) &&
            metav === nothing && algorithm in (:auto, :gls, :lbfgs)
        if phylo_mean_cell || obs_rows_cell
            keep = collect(response_observed)
            n_obs = count(keep)
            total_dof = size(Xμ, 2) + size(Xσ, 2) + 1   # + the phylo variance
            n_obs >= total_dof ||
                error("drm (Gaussian $(obs_rows_cell ? "structured mean" : "mean-phylo")): only $(n_obs) observed responses for a model " *
                      "with $(total_dof) parameters — too few to fit.")
            grp_ms = structured[2]
            labels_all = getproperty(data, grp_ms)
            labels_kept = labels_all[keep]
            if obs_rows_cell
                @warn "drm: $(length(keep) - n_obs) of $(length(keep)) rows have a missing/NaN " *
                      "response and were dropped (observed-rows fit, like drmTMB's default " *
                      "`miss_control(response = \"drop\")`). Use `drm_listwise` to preprocess " *
                      "explicitly, or supply complete responses, to silence this."
                _drop_scope_weight_rows!(keep)
                if structured[1] !== :phylo
                    _group_index(labels_all; col = grp_ms)   # the missing-label refusal, as before
                    levels_all = unique(_group_key.(labels_all))
                    levels_kept = unique(_group_key.(labels_kept))
                    if levels_kept != levels_all
                        pos_all = Dict(l => i for (i, l) in enumerate(levels_all))
                        ix = [pos_all[l] for l in levels_kept]
                        G_all = length(levels_all)
                        if structured[1] === :relmat && K isa AbstractMatrix && size(K, 1) == G_all
                            K = K[ix, ix]
                        elseif structured[1] === :animal && A isa AbstractMatrix && size(A, 1) == G_all
                            A = A[ix, ix]
                        elseif structured[1] === :spatial && coords isa AbstractMatrix && size(coords, 1) == G_all
                            coords = coords[ix, :]
                        elseif structured[1] === :spatial && coords isa AbstractVector && length(coords) == G_all
                            coords = coords[ix]
                        end
                    end
                end
            end
            y = Float64.(y[keep]); Xμ = Xμ[keep, :]; Xσ = Xσ[keep, :]
            data = NamedTuple{(grp_ms,)}((labels_kept,))
            response_observed = trues(n_obs)
            has_missing_response = false
        elseif !(isempty(re) && isempty(sigma_re) && structured === nothing &&
                 metav === nothing && length(all_structured) == 0)
            throw(ArgumentError("drm: missing Gaussian responses are currently supported for " *
                "fixed-effect univariate location-scale models, the σ-phylo location-scale " *
                "route, and the phylo-MEAN cell (`phylo(1 | g)` on the mean with `sigma ~ 1`, " *
                "fitted as observed rows + full tree, matching drmTMB's " *
                "`response = \"include\"`), and a single relmat/animal/spatial term or the dense " *
                "phylo fallback (observed rows; a level with no observed row leaves the model); " *
                "with a `(… | g)` random effect or `meta_V` and no " *
                "structured term, those rows are dropped. This is a ROUTE-level restriction, not a " *
                "family-level one — DRModels.jl's engine has no missing-response handling for a " *
                "structured (phylo/relmat/animal/spatial) mean term beside another random " *
                "effect, `meta_V` or a second structured term, or with an `algorithm` other " *
                "than the default, whose positional row-to-level matching is " *
                "not subset-safe (#482). Dropping the missing-response rows before calling " *
                "`drm` (matching `missing = miss_control(response = \"drop\")` at the R " *
                "bridge, or `drm_listwise` natively) is the supported route there."))
        end
    end
    # Simultaneous mean + sigma random intercepts (#745, twin drmTMB #1287):
    # `y ~ x + (1 | g), sigma ~ (1 | g)`. drmTMB admits this by handing TMB the
    # full random vector (u_mu, u_sigma) and letting its black-box nested
    # Laplace integrate both jointly (`src/drmTMB.cpp` model_type 1, independent
    # `dnorm(u_mu,0,1)` / `dnorm(u_sigma,0,1)` priors, no cross-dpar correlation
    # unless a coupled `(1 | tag | group)` tag is used — not this formula).
    # Dispatched BEFORE the sigma-RE-only branch below (which refuses this
    # exact combination) so the twin gap does not silently fall through to it.
    if !isempty(sigma_re) && !isempty(re)
        (structured === nothing && metav === nothing) ||
            error("drm (Gaussian): a random effect on `sigma` combined with a mean random " *
                  "effect does not support a structured (phylo/relmat/animal/spatial) mean " *
                  "marker or `meta_V(...)` yet (#745 covers the plain `(1 | g)` + `(1 | g)` cell)")
        # Labelled `(1 | p | g)` in both mu and sigma: correlated intercept pair.
        if any(t -> _gsl_re_label(t[1]) !== nothing, vcat(re, sigma_re))
            return _withformula(_drm_gaussian_musigma_corr(fam, f, re, sigma_re, y, Xμ, Xσ,
                                                           nmμ, nmσ, data, g_tol;
                                                           reml = method === :REML), f)
        end
        mean_kind = length(re) == 1 ? _re_kind(re[1][1]) : (:multiple, nothing)
        mean_kind[1] in (:intercept, :corr) ||
            error("drm (Gaussian): simultaneous mean + `sigma` random effects support a " *
                  "single mean random INTERCEPT `(1 | g)` or a single correlated intercept " *
                  "+ slope `(1 + x | g)` (no `(0 + x | g)`, no crossed/multiple " *
                  "terms) — got $(length(re)) term(s) on the mean")
        (length(sigma_re) == 1 && _re_kind(sigma_re[1][1])[1] === :intercept) ||
            error("drm (Gaussian): simultaneous mean + `sigma` random effects support a " *
                  "single `sigma` random INTERCEPT `(1 | g)` — got $(length(sigma_re)) term(s)")
        mgrp = re[1][2]; sgrp = sigma_re[1][2]
        # Different grouping factors: the per-group 2×2 block of the same-group route does not
        # apply; the dense Laplace engine with one latent field per factor does (constant SDs).
        mgrp === sgrp ||
            return _drm_gaussian_sigma_ranef_blocks(f, fam, y, Xμ, Xσ, re, sigma_re, nmμ, nmσ, data, g_tol, true)
        # Rows with a missing response never reach this point on a `(… | g)` route: they are
        # dropped first, with a warning (#1089, `_fit_observed_response_rows`), so the fit below
        # sees complete responses. `method === :REML` is refused by the generic validator above EXCEPT for the
        # labelled `(1 | p | g)` pair in both mu and sigma (`reml_musigma_corr`), which is
        # served by the labelled branch just before this comment; every other shape here is
        # ML/complete-response only by construction.
        gidx, G = _group_index(getproperty(data, mgrp); col = mgrp)
        if mean_kind[1] === :corr      # (1 + x | g) on the mean + (1 | g) on sigma (#960)
            xs = Float64.(getproperty(data, mean_kind[2]))
            return _withformula(_fit_rs_sigma_ranef_gaussian(fam, y, Xμ, Xσ, gidx, G, xs,
                                                             nmμ, nmσ, mgrp, g_tol), f)
        end
        return _withformula(_fit_musigma_ranef_gaussian(fam, y, Xμ, Xσ, gidx, G, nmμ, nmσ, mgrp, g_tol), f)
    end
    if !isempty(sigma_re)                                      # random effect on log σ
        (isempty(re) && structured === nothing && metav === nothing) ||
            error("a random effect on `sigma` must be the only random structure (the mean must be fixed effects)")
        # Beyond one `(1 | g)`: sigma slopes, two sigma groups (constant SDs, dense Laplace);
        # shapes outside that list are refused by name inside.
        (length(sigma_re) == 1 && _re_kind(sigma_re[1][1])[1] === :intercept) ||
            return _drm_gaussian_sigma_ranef_blocks(f, fam, y, Xμ, Xσ, re, sigma_re, nmμ, nmσ, data, g_tol, true)
        sgrp = sigma_re[1][2]
        gidx, G = _group_index(getproperty(data, sgrp); col = sgrp)
        # #2180: admitted by the REML gate above (`reml_sigma_only`); the restricted objective is
        # always drmTMB's Laplace one (`marginal` other than `:LA` is refused with REML).
        method === :REML &&
            return _withformula(_fit_sigma_ranef_gaussian_reml(fam, y, Xμ, Xσ, gidx, G, nmμ, nmσ,
                                                               sgrp, g_tol), f)
        return _withformula(_fit_sigma_ranef_gaussian(fam, y, Xμ, Xσ, gidx, G, nmμ, nmσ, sgrp, g_tol;
                                                      laplace = laplace, aghq = aghq), f)
    end
    # Meta-analysis with random intercepts on the mean (Arc 2): `meta_V(v)` plus
    # any mix of `(1 | g)`, `phylo(1 | g)`, `relmat(1 | g)`, `animal(1 | g)`.
    # Dispatched BEFORE the structured and ordinary random-effect routes below:
    # those have no known-variance term, and the `meta_V`-only route below has
    # no random effect, so reaching either one silently fitted a different model
    # (measured against drmTMB at da8b3f871; see `_fit_meta_gaussian_re`).
    if metav !== nothing && (!isempty(re) || !isempty(all_structured))
        _meta_re_term = "`meta_V(...)` with a random effect on the mean"
        algorithm in (:auto, :gls, :lbfgs) ||
            throw(ArgumentError("drm: `algorithm = :$(algorithm)` is not implemented for " *
                "$(_meta_re_term); that route is the dense closed-form marginal (use `algorithm = :auto`)."))
        sparse === true &&
            throw(ArgumentError("drm: `sparse = true` is not implemented for $(_meta_re_term)."))
        penalty === nothing ||
            throw(ArgumentError("drm: `penalty` is not wired for $(_meta_re_term)."))
        comps = Any[]
        for (rl, grp) in re
            _re_kind(rl)[1] === :intercept ||
                throw(ArgumentError("drm: only random INTERCEPTS `(1 | g)` are implemented " *
                    "alongside `meta_V(...)`; a random slope with known sampling variances " *
                    "is not implemented on this engine yet."))
            gidx, G = _group_index(getproperty(data, grp); col = grp)
            push!(comps, (gidx, G, nothing, String(grp)))
        end
        for (kind, grp) in all_structured
            if kind === :phylo
                tree === nothing && error("phylo(1 | $grp) needs `tree = …`")
                phy = tree isa AbstractString ? augmented_phy(tree) : tree
                _warn_if_tree_not_unit_height(phy)
                # Rows → tree leaves BY NAME (#482), never by first-seen order.
                gidx = _phylo_mean_leaf_index(phy, getproperty(data, grp))
                G = phy.n_leaves
                # RAW branch-length tip covariance (unlike the sparse phylo-mean
                # route, which has reported the correlation scale since #979; the
                # R bridge converts from this one, × sqrt(mean root-to-tip depth)). On an
                # ultrametric tree — the only kind drmTMB accepts — this is
                # height × the tip correlation, so the model and logLik are
                # drmTMB's exactly; only the SD's unit differs.
                Cmat = sigma_phy_dense(phy; σ²_phy = 1.0)
            elseif kind === :relmat || kind === :animal
                gidx, G = _group_index(getproperty(data, grp); col = grp)
                Cmat = _resolve_structured_matrix(kind, grp, G; K = K, A = A, tree = tree, coords = coords)
            else
                throw(ArgumentError("drm: `$(kind)(1 | $grp)` is not implemented alongside " *
                    "`meta_V(...)`; phylo, relmat and animal are."))
            end
            push!(comps, (gidx, G, Matrix(_pd_chol_or_throw(Cmat, "the `$(kind)(1 | $grp)` covariance alongside `meta_V(...)`").L), String(grp)))
        end
        grps = [c[4] for c in comps]
        allunique(grps) ||
            throw(ArgumentError("drm: two random components alongside `meta_V(...)` share a " *
                "grouping factor ($(join(grps, ", "))); give each component its own grouping " *
                "column. (A phylo(1 | sp) + (1 | sp) pair is not implemented on this route.)"))
        _require_finite_data_column(data, metav; label="meta_V($(metav))")
        vv = Float64.(getproperty(data, metav))
        return _withformula(_fit_meta_gaussian_re(fam, y, Xμ, Xσ, vv, comps, nmμ, nmσ, g_tol;
                                                  reml = method === :REML), f)
    end
    # Two structured components in one fit (e.g. phylo(1|species) + relmat(1|id)):
    # a separate variance component each, latent field = their sum. Dense first cut.
    if length(all_structured) >= 2
        length(all_structured) == 2 ||
            error("at most two structured components are supported in one Gaussian fit " *
                  "(got $(length(all_structured)): $(all_structured))")
        isempty(re) && isempty(sigma_re) && metav === nothing ||
            error("two structured components must be the only random structure on the mean, " *
                  "with a fixed-effect `sigma`")
        (kind1, grp1), (kind2, grp2) = all_structured
        grp1 === grp2 && error("the two structured components must use different grouping factors")
        gidx1, G1 = _structured_group_index(kind1, grp1, getproperty(data, grp1), tree)
        gidx2, G2 = _structured_group_index(kind2, grp2, getproperty(data, grp2), tree)
        # Opt-in sparse O(p) path (#225/#232): augmented-latent + sparse Cholesky +
        # Takahashi-selected-inverse gradient. Same model, same MLE; default
        # (:auto) stays on the verified dense path.
        if algorithm === :sparse
            # END-TO-END sparse: a phylo component feeds the ROOT-CONDITIONED
            # augmented tree precision DIRECTLY (no dense Ck inversion) — true O(p)
            # (#232). A relmat/animal component still resolves its dense relatedness
            # K and uses Qk = K⁻¹ (the matrix is the user-supplied input). The
            # residual scale honours `sigma ~ x` (D → diag).
            comp1 = _sparse_struct_comp(kind1, grp1, G1, gidx1; K = K, A = A, tree = tree)
            comp2 = _sparse_struct_comp(kind2, grp2, G2, gidx2; K = K, A = A, tree = tree)
            # A phylo component here is on the tip CORRELATION scale (unit leaf
            # variance, `_phylo_aug_comp`); record it for the bootstrap simulator.
            return _withphyloscale(_withformula(_fit_two_structured_gaussian_sparse_spec(fam, y, Xμ, Xσ,
                comp1, comp2, nmμ, nmσ, g_tol), f), :correlation)
        end
        C1 = _resolve_structured_matrix(kind1, grp1, G1; K = K, A = A, tree = tree, coords = coords)
        C2 = _resolve_structured_matrix(kind2, grp2, G2; K = K, A = A, tree = tree, coords = coords)
        return _withphyloscale(_withformula(_fit_two_structured_gaussian(fam, y, Xμ, gidx1, G1, C1,
            gidx2, G2, C2, nmμ, grp1, grp2, g_tol; reml = method === :REML), f), :correlation)
    end
    # Arc 2 `structured_with_ordinary_bar`: one structured marker PLUS ordinary
    # `(1 | h)` bars. Every fitter below takes the marker alone and would
    # silently DROP the bars (measured: phylo(1 | sp) + (1 | h) returned the
    # marker-only logLik), so route the combination to its own engine first.
    # A phylo marker here maps rows to tips by name and is fitted against the tip
    # CORRELATION (`_phylo_correlation`); record that scale (`DrmFit.phylo_scale`).
    if structured !== nothing && !isempty(re)
        return _withphyloscale(_withformula(_drm_gaussian_structured_plus_ranef(fam, structured,
            re, metav, y, Xμ, Xσ, nmμ, nmσ, data; K = K, A = A, tree = tree,
            algorithm = algorithm, penalty = penalty, g_tol = g_tol, reml = method === :REML), f), :correlation)
    end
    if structured !== nothing
        kind, grp = structured
        gidx, G = _group_index(getproperty(data, grp); col = grp)
        if kind === :spatial
            coords === nothing && error("spatial(1 | $grp) needs `coords = …`")
            _require_finite_inputs(; coords=coords)
            cmat = Matrix{Float64}(coords)
            size(cmat, 1) == G || error("coords must have $G rows (one per `$grp` level)")
            # drmTMB's kernel: the range is FIXED at the median positive pairwise distance
            # (`_gaussian_spatial_sd_kernel`), not estimated. This is the relmat route with that K.
            G >= 2 || error("spatial(1 | $(grp)) needs at least 2 distinct sites; got G=$(G).")
            all(iszero, [sqrt(sum(abs2, cmat[k, :] .- cmat[l, :])) for k in 1:G for l in (k+1):G]) &&
                error("spatial(1 | $(grp)): all site coordinates coincide; the median pairwise " *
                      "distance that fixes the spatial range is not defined. Check for dropped coordinate variation.")
            Ksp = _gaussian_spatial_sd_kernel(cmat, G, grp)
            return _withformula(_fit_structured_gaussian(fam, y, Xμ, Xσ, gidx, G, Ksp, nmμ, nmσ, grp, g_tol;
                                                         reml = method === :REML, algorithm = algorithm), f)
        end
        Kmat = if kind === :relmat
            K === nothing && error("relmat(1 | $grp) needs `K = …`")
            _finite_user_matrix(K, "K")
        elseif kind === :animal
            A === nothing && error("animal(1 | $grp) needs the relatedness matrix `A = …`")
            _finite_user_matrix(A, "A")
        else  # :phylo
            tree === nothing && error("phylo(1 | $grp) needs `tree = …`")
            use_sparse_phylo = algorithm in (:auto, :em, :sparse, :sparse_lbfgs) &&
                isempty(re) && metav === nothing &&
                isempty(sigma_re) && _is_intercept_design(Xσ)
            if use_sparse_phylo
                phy = tree isa AbstractString ? augmented_phy(tree) : tree
                # #979: report `sd_phylo` on the tip-CORRELATION scale like every other
                # Gaussian phylo route and drmTMB. An ultrametric tree is fitted at unit
                # height (an exact reparameterisation: the same model, SD on the scale of
                # `ape::vcv(tree, corr = TRUE)`); a tree that scalar rescaling cannot
                # standardise stays on the raw scale, recorded as `:covariance`, with the
                # tree-height warning.
                phy, phylo_scale = _phylo_mean_correlation_tree(phy)
                phylo_scale === :covariance && _warn_if_tree_not_unit_height(phy)
                # Match rows to tree LEAVES BY NAME/tip-index (#482), not by the
                # generic `_group_index` position used above for relmat/animal/
                # spatial. `_group_index` numbers levels by first-seen order in
                # `data`, independent of the tree — fine when every leaf is
                # present, but a SPECIES SUBSET (e.g. after a caller drops
                # missing-response rows upstream) renumbers the remaining species
                # 1:(fewer), silently pointing rows at the WRONG tree leaves
                # instead of just failing the `G == phy.n_leaves` count check.
                # `_phylo_mean_leaf_index` is subset-tolerant: an absent leaf gets
                # no observation and stays in the phylo prior only, matching the
                # σ-phylo route's identical convention.
                gidx_phy = _phylo_mean_leaf_index(phy, getproperty(data, grp))
                algorithm in (:auto, :sparse_lbfgs) && return _withphyloscale(_withformula(
                    _fit_structured_gaussian_sparse_lbfgs(fam, y, Xμ, Xσ, gidx_phy, phy.n_leaves, phy, nmμ, nmσ, grp, g_tol;
                                                          penalty = penalty, reml = method === :REML), f), phylo_scale)
                # The conjugate-EM variant maximises a different surrogate; adding a
                # prior to it is a separate derivation, not a wiring change.
                penalty === nothing ||
                    throw(ArgumentError("drm: `penalty` is not wired for `algorithm = :$(algorithm)` " *
                                        "(the conjugate-EM phylo variant). Use `algorithm = :auto` or " *
                                        "`:sparse_lbfgs` for a penalized phylo fit."))
                return _withphyloscale(_withformula(
                    _fit_structured_gaussian_em(fam, y, Xμ, Xσ, gidx_phy, phy.n_leaves, phy, nmμ, nmσ, grp, g_tol), f), phylo_scale)
            end
            penalty === nothing ||
                throw(ArgumentError("drm: `penalty` is only wired for the sparse phylo route. This model " *
                                    "fell back to the dense structured fitter (extra random effects, " *
                                    "`meta_V`, or a non-constant `sigma` design alongside `phylo(1 | $grp)`)."))
            _phylo_correlation(tree)
        end
        # Dense phylo fallback: rows → tree tips BY NAME (#482), as on the sparse
        # route above, not by the first-seen `gidx` used for relmat/animal. The SD
        # is on the tip CORRELATION scale (`Kmat`); record that for the bootstrap.
        kind === :phylo &&
            ((gidx, G) = _structured_group_index(kind, grp, getproperty(data, grp), tree))
        size(Kmat) == (G, G) || error("structured matrix must be $(G)×$(G) (the number of `$grp` levels)")
        return _withphyloscale(_withformula(
            _fit_structured_gaussian(fam, y, Xμ, Xσ, gidx, G, Kmat, nmμ, nmσ, grp, g_tol;
                                     reml = method === :REML, algorithm = algorithm), f), :correlation)
    end
    if metav !== nothing
        _require_finite_data_column(data, metav; label="meta_V($(metav))")
        vv = Float64.(getproperty(data, metav))    # known sampling variances
        return _withformula(_fit_meta_gaussian(fam, y, Xμ, Xσ, vv, nmμ, nmσ, g_tol;
                                               reml = method === :REML,
                                               prior_w = _ctl_weights_or_nothing(length(y))), f)
    end
    if isempty(re)
        if has_missing_response
            return _withformula(_fit_fixed_gaussian_missing_response(
                fam, y, Xμ, Xσ, nmμ, nmσ, g_tol, method), f)
        end
        if method === :REML
            return _withformula(_fit_fixed_gaussian_reml(fam, y, Xμ, Xσ, nmμ, nmσ, g_tol), f)
        end
        return _withformula(_fit_fixed_gaussian(fam, y, Xμ, Xσ, nmμ, nmσ, g_tol), f)
    end
    if isempty(sigma_re)
        cc_split = _corr_crossed_split(re)
        if cc_split !== nothing         # (1 + x | g) + (1 | h): dense correlated-block route
            return _withformula(_drm_gaussian_corr_crossed(f, fam, cc_split, re, sdpp, sdp,
                structured, structured_sigma, sigma_re, metav, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, g_tol, method, algorithm), f)
        end
        mc = length(re) == 1 ? _re_multi_corr_vars(re[1][1]) : nothing
        if mc !== nothing && length(mc) ≥ 2         # (1 + x + z [+ w] | g), no sd()
            return _withformula(_drm_gaussian_ordinary_q34_sd(f, fam, sdpp, re, [mc],
                structured, structured_sigma, sigma_re, metav, has_missing_response,
                y, Xμ, Xσ, nmμ, nmσ, data, g_tol, method, algorithm), f)
        end
    end
    re_kinds = [_re_kind(rl) for (rl, _) in re]
    if length(re) == 1 && re_kinds[1][1] === :corr           # (1 + x | g)
        (_, grp) = re[1]; (_, var) = re_kinds[1]
        gidx, G = _group_index(getproperty(data, grp); col = grp)
        _require_finite_data_column(data, var)
        xs = Float64.(getproperty(data, var))
        return _withformula(_fit_correlated_ranef_gaussian(fam, y, Xμ, Xσ, gidx, G, xs, nmμ, nmσ, grp, g_tol;
                                                          reml = method === :REML), f)
    end
    any(k -> k[1] === :corr, re_kinds) &&
        error("a correlated `(1 + x | g)` block can only be combined with random intercepts `(1 | h)` on other groupings")
    if length(re) == 1                                        # single scalar component
        (_, grp) = re[1]; (kind, var) = re_kinds[1]
        gidx, G = _group_index(getproperty(data, grp); col = grp)
        kind === :intercept || _require_finite_data_column(data, var)
        w = kind === :intercept ? ones(length(y)) : Float64.(getproperty(data, var))
        reml_here = method === :REML
        # drmTMB `weights` (row log-lik multipliers) are read only for a single ordinary
        # `(1 | g)` intercept; `_ctl_preflight` admits no other random-effect shape.
        prior_w = kind === :intercept ? _ctl_weights_or_nothing(length(y)) : nothing
        return _withformula(_fit_ranef_gaussian(fam, y, Xμ, Xσ, gidx, G, w, nmμ, nmσ, grp, g_tol;
                                               reml = reml_here, prior_w = prior_w), f)
    end
    repeated_grp = Set(g for g in last.(re) if count(==(g), last.(re)) > 1)
    comps = map(zip(re, re_kinds)) do ((_, grp), (kind, var))  # multiple scalar components
        kind === :intercept || _require_finite_data_column(data, var)
        w = kind === :intercept ? ones(length(y)) : Float64.(getproperty(data, var))
        gidx, Gk = _group_index(getproperty(data, grp); col = grp)
        # a slope on a group that carries more than one component is labelled `g:x`, so
        # `(1 | g) + (0 + x | g)` has unique SD labels (#1756); other labels are unchanged.
        (w, gidx, Gk, (kind !== :intercept && grp in repeated_grp) ? "$(grp):$(var)" : String(grp))
    end
    return _withformula(_fit_multi_ranef_gaussian(fam, y, Xμ, Xσ, comps, nmμ, nmσ, g_tol;
                                                 reml = method === :REML), f)
end

# univariate Gaussian location–scale, fixed effects only (closed form, ML)
function _fit_fixed_gaussian(fam::Gaussian, y, Xμ, Xσ, nmμ, nmσ, g_tol; prior_rows=nothing)
    n = length(y)
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    w = _ctl_weights(n)                  # prior weights: row log-lik multipliers (#931)
    sw = sum(w)                          # == n exactly when unweighted
    function data_nll(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]
        ημ = Xμ * βμ; ησ = Xσ * βσ                 # log σ
        s = zero(eltype(θ))
        @inbounds for i in 1:n
            r = y[i] - ημ[i]
            s += w[i] * (ησ[i] + 0.5 * r * r * exp(-2 * ησ[i]))
        end
        return s + 0.5 * sw * log(2π)
    end
    nll = prior_rows === nothing ? data_nll : θ -> data_nll(θ) + _fixed_prior_value(prior_rows, θ)
    βμ0 = Xμ \ y
    θ0 = zeros(pμ + pσ)
    θ0[1:pμ] .= βμ0
    θ0[pμ+1] = log(std(y - Xμ * βμ0) + eps())
    res = _ctl_optimize((x0, opts, method) -> Optim.optimize(nll, x0, method, opts; autodiff = :forward),
                       θ0; g_tol = g_tol, objective = nll)   # control: maxit / start / multi_start (#948 #994)
    θ̂ = Optim.minimizer(res)
    # #968: a (near-)constant response sends log σ → -∞ and the Hessian overflows.
    # The Hessian is always formed: the unit-free converged flag needs it even when
    # control says `se = false` and the stored covariance is left as NaN.
    H = ForwardDiff.hessian(nll, θ̂)
    Vh, hess_finite = _vcov_from_hessian_checked(H, _all_finite(y, Xμ, Xσ);
                                                context = "Gaussian location-scale")
    V = _ctl_se(θ̂) do
        Vh
    end
    # Not the iteration cap, and the Newton step in SE units. Neither `g_converged`
    # (absolute 1e-8) nor the x/f/g OR `Optim.converged` is part of this flag: at
    # residual SD 1e-4 a line-search stall at the optimum fails both (#983).
    converged = hess_finite && !Optim.iteration_limit_reached(res) &&
        _unitfree_converged(H, ForwardDiff.gradient(nll, θ̂))
    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ)]
    names = [:mu => nmμ, :sigma => nmσ]
    means = Dict(:mu => Xμ * θ̂[1:pμ])
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => exp.(Xσ * θ̂[(pμ+1):(pμ+pσ)]))
    fit = _withiterations(
        _withnll(DrmFit(fam, blocks, names, θ̂, V, -data_nll(θ̂), n, converged && !_scale_runoff(scales),
                        means, obs, scales), nll),
        Optim.iterations(res))
    prior_rows === nothing && return fit
    return _with_fixed_priors(fit, prior_rows, data_nll)
end

# Rebuilders for the missing-response routes: refit rows are the OBSERVED ones,
# but `means`/`obs`/`scales` are restored over the FULL design so `predict`,
# `fitted` and `simulate` line up with the caller's table. Both pass all 22
# fields rather than the 19-arg compatibility constructor -- that one defaults
# `phylo_penalty`/`penalty`/`iterations` to absent, which silently reset the
# inner fit's recorded iteration count to -1 ("unknown"). The bridge exports it
# as `iterations`, so a masked-response fit reported no optimiser effort while
# the identical complete-case fit reported 7 (#646).
function _with_full_fixed_gaussian_rows(fit::DrmFit, y_full, Xμ_full, Xσ_full)
    rμ = _block_range(fit, :mu)
    rσ = _block_range(fit, :sigma)
    means = Dict(:mu => Xμ_full * fit.theta[rμ])
    obs = Dict(:mu => Vector{Float64}(y_full))
    scales = Dict(:sigma => exp.(Xσ_full * fit.theta[rσ]))
    return DrmFit(
        fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov,
        fit.loglik, fit.nobs, fit.converged, means, obs, scales,
        fit.formula, fit.nll, fit.nllgrad, fit.ranef,
        fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal,
        fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale,
        fit.uncertainty, fit.geometry,
    )
end

function _fit_fixed_gaussian_missing_response(fam::Gaussian, y, Xμ, Xσ, nmμ, nmσ, g_tol, method::Symbol)
    observed = _observed_response_mask(y)
    n_observed = count(observed)
    n_observed > 0 ||
        throw(ArgumentError("drm: at least one Gaussian response must be observed"))
    n_observed >= size(Xμ, 2) + size(Xσ, 2) ||
        throw(ArgumentError("drm: only $(n_observed) observed Gaussian responses for a model with " *
            "$(size(Xμ, 2) + size(Xσ, 2)) fixed-effect parameters ($(size(Xμ, 2)) mean + " *
            "$(size(Xσ, 2)) scale) — too few to fit. Use `drm_listwise` or supply more complete responses."))
    # Residual-dof-0 (saturated) guard, mirroring the σ-phylo path: when the
    # observed count exactly equals the fixed-effect parameter count the mean
    # interpolates the data, residuals collapse to ~0 and log σ is driven to −∞,
    # so the returned logLik/SEs are meaningless — warn rather than fit silently.
    n_observed > size(Xμ, 2) + size(Xσ, 2) ||
        @warn "drm: $(n_observed) observed Gaussian responses equals the " *
              "$(size(Xμ, 2) + size(Xσ, 2)) fixed-effect parameters (residual dof 0); the fit is " *
              "saturated (the mean interpolates the data, log σ → −∞) and inference is unreliable."

    # Drop missing/NaN-response rows (observed-rows fit), matching glmmTMB's default
    # na.action — but WARN so it is never silent (the #258 contract; mirrors the
    # non-Gaussian _fit_observed_response_rows wrapper).
    _warn_dropped_response("drm: $(length(observed) - n_observed) of $(length(observed)) rows have a missing/NaN " *
          "response and were dropped (observed-rows fit, like glmmTMB's default na.action). " *
          "Use `drm_listwise` to preprocess explicitly, or supply complete responses, to silence this.")

    _drop_scope_weight_rows!(observed)   # weights follow their rows, as in R's `na.omit`
    y_obs = Vector{Float64}(y[observed])
    Xμ_obs = Matrix{Float64}(Xμ[observed, :])
    Xσ_obs = Matrix{Float64}(Xσ[observed, :])
    fit_obs = method === :REML ?
        _fit_fixed_gaussian_reml(fam, y_obs, Xμ_obs, Xσ_obs, nmμ, nmσ, g_tol) :
        _fit_fixed_gaussian(fam, y_obs, Xμ_obs, Xσ_obs, nmμ, nmσ, g_tol)
    return _with_full_fixed_gaussian_rows(fit_obs, y, Xμ, Xσ)
end

function _formula_response_observed_mask(f::DrmFormula, data)
    _, observed1 = _coerce_response_column(_table_column(data, f.response); name=String(f.response))
    f.response2 === nothing && return observed1
    _, observed2 = _coerce_response_column(_response_column(data, f.response2);
                                           name=string(f.response2))
    length(observed1) == length(observed2) ||
        throw(ArgumentError("drm: the two response columns have different lengths"))
    return observed1 .& observed2
end

function _subset_table_rows(data, rows)
    cols = Tables.columntable(data)
    names = Tuple(Symbol(k) for k in keys(cols))
    vals = map(names) do k
        col = getproperty(cols, k)
        collect(col)[rows]
    end
    return NamedTuple{names}(Tuple(vals))
end

function _fit_observed_response_rows(fitfun::Function, f::DrmFormula, data)
    # #1089: rows with a `missing` predictor are dropped first (with a warning
    # that gives the count), and the fit starts again on the remaining rows.
    data_cc = _drop_missing_predictor_rows(f, data)
    data_cc === data || return fitfun(data_cc)
    observed = _formula_response_observed_mask(f, data)
    all(observed) && return nothing
    count(observed) > 0 ||
        throw(ArgumentError("drm: at least one response row must be observed"))
    # Missing/NaN RESPONSE rows are dropped (observed-rows fit), matching glmmTMB's
    # default `na.action`. Warn so it is never SILENT (reconciles #241 auto-handling
    # with #258's "not silently fit" contract). Missing predictors were dropped above.
    ndrop = count(!, observed)
    _warn_dropped_response("drm: $(ndrop) of $(length(observed)) rows have a missing/NaN response and were " *
          "dropped (observed-rows fit, like glmmTMB's default na.action). Use `drm_listwise` " *
          "to preprocess explicitly, or supply complete responses, to silence this.")
    _drop_scope_weight_rows!(observed)   # weights follow their rows, as in R's `na.omit`
    fit_observed = fitfun(_subset_table_rows(data, observed))
    return _with_full_response_rows(fit_observed, f, data)
end

# After the rows with a missing response are dropped, an UNLABELLED `K`, `A` or `coords`
# is still in order of first appearance of the FULL data, but `relmat` / `animal` /
# `spatial` read it in order of first appearance of the remaining rows (#482), so the
# groups would be paired with the wrong rows. Re-index it to the remaining levels, as
# the Gaussian observed-rows route does. Left alone: a matrix already sized for the
# remaining levels, input matched by label (`ids`, a table, a Dict), and `phylo`.
function _relatedness_for_observed_rows(f::DrmFormula, data, data_observed, K, A, coords, ids)
    K0, A0, coords0 = K, A, coords   # index the originals: a term may appear on two parameters
    for (_, rhs) in f.forms, (kind, grp) in _collect_structured(rhs)
        kind === :phylo && continue
        levels_all = unique(_group_key.(skipmissing(_table_column(data, grp))))   # a missing label is not a level
        levels_kept = unique(_group_key.(skipmissing(_table_column(data_observed, grp))))
        isequal(levels_kept, levels_all) && continue
        pos = Dict(l => i for (i, l) in enumerate(levels_all))
        ix = [pos[l] for l in levels_kept]
        G = length(levels_all)
        if kind === :relmat && K0 isa AbstractMatrix && size(K0, 1) == G
            K = K0[ix, ix]
        elseif kind === :animal && ids === nothing && A0 isa AbstractMatrix && size(A0, 1) == G
            A = A0[ix, ix]
        elseif kind === :spatial && (ids === nothing || _animal_group(f) !== nothing)
            if coords0 isa AbstractMatrix && size(coords0, 1) == G
                coords = coords0[ix, :]
            elseif coords0 isa AbstractVector && length(coords0) == G
                coords = coords0[ix]
            end
        end
    end
    return K, A, coords
end

function _full_response_obs(f::DrmFormula, data)
    y, observed1 = _coerce_response_column(_table_column(data, f.response); name=String(f.response))
    f.response2 === nothing && return Dict(:mu => y)
    y2, observed2 = _coerce_response_column(_response_column(data, f.response2);
                                          name=string(f.response2))
    ntr = y .+ y2
    prop = y ./ ntr
    prop[.!(observed1 .& observed2)] .= NaN
    return Dict(:mu => prop)
end

function _full_trials(f::DrmFormula, data)
    y, observed1 = _coerce_response_column(_table_column(data, f.response); name=String(f.response))
    f.response2 === nothing && return ones(length(y))
    y2, observed2 = _coerce_response_column(_response_column(data, f.response2);
                                          name=string(f.response2))
    ntr = y .+ y2
    ntr[.!(observed1 .& observed2)] .= NaN
    return ntr
end

function _cumulative_full_components(fit::DrmFit, data)
    f = fit.formula
    forms = Dict(f.forms)
    fixed_mu, _, _, _ = _split_ranef(forms[:mu])
    nrows = length(_table_column(data, f.response))
    # Keep the real response so a missing row is not treated as observed when
    # the full-length score is rebuilt.
    _, Xμ, nmμ = _design(f.response, fixed_mu, data)
    ic = findfirst(==("(Intercept)"), nmμ)
    if ic !== nothing
        keep = setdiff(1:length(nmμ), ic)
        Xμ = Xμ[:, keep]
    end
    β = coef(fit, :mu)
    δ = coef(fit, :cutpoints)
    nc = length(δ)
    K = nc + 1
    cuts = similar(δ)
    cuts[1] = δ[1]
    for k in 2:nc
        cuts[k] = cuts[k - 1] + exp(δ[k])
    end
    η = length(β) == 0 ? zeros(nrows) : Xμ * β
    score = Vector{Float64}(undef, nrows)
    for i in 1:nrows
        sc = 0.0
        for k in 1:K
            pk = k == 1 ? _logistic(cuts[1] - η[i]) :
                 k == K ? 1 - _logistic(cuts[nc] - η[i]) :
                 _logistic(cuts[k] - η[i]) - _logistic(cuts[k - 1] - η[i])
            sc += k * pk
        end
        score[i] = sc
    end
    return score, η, Float64.(cuts)
end

function _full_means_and_scales(fit::DrmFit, data)
    if fit.family isa CumulativeLogit
        score, η, cuts = _cumulative_full_components(fit, data)
        return Dict(:mu => score), Dict(:ordinal_eta => η, :ordinal_cuts => cuts)
    end

    if fit.family isa ZeroOneBeta
        params = _predict_parameters_zero_re(fit, data; type = :link)
        βmu = _logistic.(clamp.(params[:mu], -30.0, 30.0))
        zoi = _logistic.(clamp.(params[:zoi], -30.0, 30.0))
        coi = _logistic.(clamp.(params[:coi], -30.0, 30.0))
        scales = Dict(
            :beta_mu => βmu,
            :sigma => exp.(params[:sigma]),
            :zoi => zoi,
            :coi => coi,
        )
        return Dict(:mu => (1 .- zoi) .* βmu .+ zoi .* coi), scales
    end

    params = _predict_parameters_zero_re(fit, data)
    means = Dict(:mu => params[:mu])

    scales = Dict{Symbol,Vector{Float64}}()
    for (p, value) in params
        p === :mu && continue
        scales[p] = value
    end
    if fit.family isa Binomial || fit.family isa BetaBinomial
        scales[:trials] = _full_trials(fit.formula, data)
    end
    if fit.family isa Student && haskey(params, :nu)
        scales[:eta_nu] = Float64.(predict_parameters(fit, data; type = :link)[:nu])
    end
    return means, scales
end

# #1659: rows whose factor level the fit never saw (it occurs only on missing-response rows) have
# no prediction; they stay NaN in the full-length means instead of raising the `predict` error.
function _full_means_and_scales_known_levels(fit::DrmFit, f::DrmFormula, data)
    levs = get(f.schema_cache[], _FACTOR_LEVELS_KEY, nothing)
    levs isa Dict || return _full_means_and_scales(fit, data)
    cols = Tables.columntable(data)
    n = length(_table_column(data, f.response))
    known = trues(n)
    for (c, lv) in levs
        haskey(cols, c) || continue
        known .&= [ismissing(v) || v in lv for v in cols[c]]
    end
    all(known) && return _full_means_and_scales(fit, data)
    means, scales = _full_means_and_scales(fit, _subset_rows_narrowed(cols, known))
    expand(v) = (v isa AbstractVector && length(v) == count(known)) ?
        (out = fill(NaN, n); out[known] = v; out) : v
    return Dict(k => expand(v) for (k, v) in means),
           Dict(k => (k === :ordinal_cuts ? v : expand(v)) for (k, v) in scales)
end

function _with_full_response_rows(fit::DrmFit, f::DrmFormula, data)
    means, scales = _full_means_and_scales_known_levels(fit, f, data)
    # Rebuild rowwise predictions on the original data, while retaining
    # family-specific fit metadata that is not a distributional parameter
    # (e.g. group-level SDs, group indices, and quadrature settings).
    scales = merge(fit.scales, scales)
    if fit.ranef isa LocOnlyRanef && !haskey(scales, :cond_fit_eta_re)
        # sparse / EM `phylo(1 | g)` keep the CONDITIONAL mean in `means[:mu]`, which the
        # rebuild above replaces with the population prediction on every input row. Keep the
        # modes as the link-scale gap between the two, on the used rows, for `fitted()`.
        link = fit.family isa LogNormal ? log : identity
        _record_cond_fit!(scales, link.(fit.means[:mu]) .- fit.ranef.mu_fixed)
    end
    obs = _full_response_obs(f, data)
    return DrmFit(
        fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov,
        fit.loglik, fit.nobs, fit.converged, means, obs, scales,
        fit.formula, fit.nll, fit.nllgrad, fit.ranef,
        fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal,
        fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale,
        fit.uncertainty, fit.geometry,
    )
end

# ---------------------------------------------------------------------------
# REML for the fixed-effect Gaussian location–scale model (issue #11, slice 2).
#
# Standard restricted maximum likelihood (Patterson & Thompson 1971; Harville
# 1974) for the heteroscedastic linear model
#
#     y_i ~ N(Xμ_i β_μ, σ_i²),   log σ_i = Xσ_i β_σ.
#
# REML profiles out the mean fixed effects β_μ jointly with the scale, and adds
# the −½ logdet(Xμ' Σ⁻¹ Xμ) restriction term to the profile log-likelihood. With
# W = diag(σ_i⁻²) the profiled β̂_μ(β_σ) is the weighted-least-squares estimate
# solving (Xμ' W Xμ) β̂_μ = Xμ' W y, and the restricted log-likelihood is
#
#     ℓ_R(β_σ) = ℓ_P(β̂_μ(β_σ), β_σ) − ½ logdet(Xμ' W Xμ) + (pμ/2) log(2π),
#
# i.e. the same data fit as ML but with the residual scale corrected for the pμ
# degrees of freedom spent estimating β_μ. The defining consequence is that the
# REML residual variance is LARGER (less downward-biased) than the ML one — the
# classic n vs (n − pμ) divisor in the homoscedastic special case.
#
# HONEST LIMITS (ship these — see report/reml-wiring-design.md):
#   * Scope: fixed-effect univariate Gaussian location–scale ONLY (no random
#     effects, no structured/phylo/meta terms, not the bivariate q=4 path — those
#     are gated by slice 1 / #187). REML is OPT-IN and EXPERIMENTAL.
#   * The correction inflates the SCALE estimate; it does not change β̂_μ at the
#     optimum (β̂_μ is the same WLS estimate ML would give at the REML β_σ).
#   * REML log-likelihoods are NOT comparable across different MEAN structures
#     (the error-contrast basis differs) — model selection must stay on ML. The
#     aic/bic/lrtest guard enforces this.
"""
    _fit_fixed_gaussian_reml(fam, y, Xμ, Xσ, nmμ, nmσ, g_tol) -> DrmFit

REML fit of the fixed-effect Gaussian location–scale model. Profiles out β_μ by
weighted least squares and optimises the restricted log-likelihood over β_σ; β̂_μ
is recovered as the final WLS estimate. The returned `DrmFit` carries
`estim_method = :REML`, `reml_loglik`, and `ml_loglik` (the plain ML log-lik at
the REML parameters, for reference). Internal — reached via `drm(...; method = :REML)`.
"""
function _fit_fixed_gaussian_reml(fam::Gaussian, y, Xμ, Xσ, nmμ, nmσ, g_tol)
    n = length(y)
    # REML profiles the mean out, so prior weights would also change the
    # restricted-likelihood correction; refuse them by name (#931).
    _ctl_weights(n; supported = false, route = "the Gaussian REML route (`method = :REML`)")
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    const_2pi = 0.5 * n * log(2π)

    # Profiled β̂_μ(β_σ): weighted least squares with W = diag(exp(-2 ησ)).
    # Returns (β̂_μ, residuals, logdet(Xμ' W Xμ)) — all differentiable in β_σ.
    function profile_bmu(βσ)
        # `w`, `βμ` and `r` are local: the enclosing function assigns the same name later, and a
        # captured `w` would be shared by threaded calls of the stored objective.
        local w, βμ, r
        ησ = Xσ * βσ
        w = exp.(-2 .* ησ)                 # σ_i^{-2}
        XtW = Xμ' * (w .* Xμ)              # pμ × pμ, Xμ' W Xμ
        XtWy = Xμ' * (w .* y)
        # A trial with a very negative ησ overflows w = exp(-2 ησ) to Inf, and the solve
        # below would throw on the non-finite Xμ' W Xμ. Report an infinite objective so
        # the line search backs off, as for the indefinite case below (data seed 20261221).
        all(isfinite, XtW) && all(isfinite, XtWy) ||
            return zeros(eltype(XtW), pμ), y .- zero(eltype(XtW)), ησ, oftype(XtW[1], Inf)
        # A line-search trial with a huge β_σ makes Xμ' W Xμ numerically singular or
        # indefinite, and an LU solve / `logdet` then throws (SingularException,
        # DomainError). Xμ' W Xμ is SPD wherever the objective is defined, so one
        # Cholesky factor gates the trial and serves both the solve and the logdet.
        F = cholesky(Symmetric(XtW); check = false)
        issuccess(F) ||
            return zeros(eltype(XtW), pμ), y .- zero(eltype(XtW)), ησ, oftype(XtW[1], Inf)
        βμ = F \ XtWy
        r = y .- Xμ * βμ
        return βμ, r, ησ, logdet(F)
    end

    # Restricted NEGATIVE log-likelihood over β_σ alone (β_μ profiled out).
    function nll_reml(βσ)
        _, r, ησ, ld = profile_bmu(βσ)
        isinf(ld) && return oftype(ld, Inf)
        s = zero(eltype(βσ))
        @inbounds for i in 1:n
            s += ησ[i] + 0.5 * r[i] * r[i] * exp(-2 * ησ[i])
        end
        # ℓ_R = -s - const_2pi - 0.5*ld + 0.5*pμ*log(2π);  nll = -ℓ_R.
        return s + const_2pi + 0.5 * ld - 0.5 * pμ * log(2π)
    end

    # Convergence is judged on the restricted objective with the mean profiled out.
    reml_full_nll(θ) = nll_reml(view(θ, (pμ + 1):length(θ)))
    function reml_full_grad!(g, θ)
        fill!(g, 0.0)
        g[(pμ + 1):end] .= ForwardDiff.gradient(
            nll_reml, view(θ, (pμ + 1):length(θ)))
        return g
    end

    # Warm-start β_σ from the homoscedastic residual scale (intercept), zeros else.
    βσ0 = zeros(pσ)
    βμ_ols = Xμ \ y
    βσ0[1] = log(std(y - Xμ * βμ_ols) + eps())
    # At the starting scale Xμ' W Xμ is a constant multiple of Xμ' Xμ, so a failed factor
    # here means the mean design is rank deficient (a duplicated or constant-aliased column),
    # not a line-search overflow. Say so, as the previous LU solve did by throwing, instead
    # of returning NaN estimates from the guarded objective below.
    isfinite(profile_bmu(βσ0)[4]) ||
        throw(ArgumentError("REML needs a full-rank mean design: Xμ' W Xμ is singular at the starting values (duplicated or aliased columns in the mu formula?)"))
    # HagerZhang asserts a finite value and slope inside its bracketing steps; map an
    # infinite objective or overflowing ForwardDiff partial to the finite sentinel.
    res = Optim.optimize(_safe_objective(nll_reml), βσ0, Optim.LBFGS(), Optim.Options(g_tol = g_tol); autodiff = :forward)
    βσ̂ = Optim.minimizer(res)
    βμ̂, r̂, ησ̂, _ = profile_bmu(βσ̂)
    θ̂ = vcat(βμ̂, βσ̂)

    # vcov: the covariance of (β̂_μ, β̂_σ) as drmTMB reports it under REML. The scale block
    # is the inverse Hessian of the restricted objective, Vσ. β̂_μ is the GLS estimate at
    # the fitted β_σ, so its covariance is the plug-in GLS part plus the part that comes
    # from the uncertainty in β̂_σ:
    #     Var(β̂_μ) = (Xμ' W Xμ)⁻¹ + J Vσ J',   Cov(β̂_μ, β̂_σ) = J Vσ,
    # with J = ∂β̂_μ/∂β_σ = -2 (Xμ' W Xμ)⁻¹ Xμ' diag(w .* Xσ[:, k] .* r) summed per column k.
    # With a constant sigma (`sigma ~ 1`) J is zero and this is the plug-in covariance.
    w = exp.(-2 .* ησ̂)
    # #956: guarded inverses (the ML route already uses `_vcov_from_hessian`);
    # a rank-deficient design now warns and pseudo-inverts instead of throwing.
    Vμ = _vcov_from_gram(Xμ' * (w .* Xμ); context = "Gaussian REML (mean WLS)")
    # J is formed before the Hessian call: the closures above share the name `w`, and the
    # Hessian leaves dual numbers in it.
    # A constant sigma (one constant column) has J exactly zero: at the GLS optimum Xμ' (w .* r) = 0,
    # so skip the product and keep the plug-in covariance bit for bit (rounding would otherwise
    # leave entries near 1e-15 in the cross block).
    const_sigma = pσ == 1 && all(==(Xσ[1, 1]), @view Xσ[:, 1])
    J = zeros(Float64, pμ, pσ)
    if !const_sigma
        for k in 1:pσ
            J[:, k] = -2 .* (Vμ * (Xμ' * (w .* Xσ[:, k] .* r̂)))
        end
    end
    Hσ = ForwardDiff.hessian(nll_reml, βσ̂)
    Vσ = _vcov_from_hessian(Hσ; context = "Gaussian REML (scale)")
    V = _derived_vcov(v -> _joint_vcov(Vμ, J, v), Vσ, (pμ+1):(pμ+pσ))

    # Both log-likelihoods at the REML estimate.
    reml_ll = -nll_reml(βσ̂)
    # Plain ML log-lik at the SAME (β̂_μ, β̂_σ) — for reference / cross-structure use.
    ml_ll = let s = 0.0
        @inbounds for i in 1:n
            s += ησ̂[i] + 0.5 * r̂[i] * r̂[i] * exp(-2 * ησ̂[i])
        end
        -(s + const_2pi)
    end

    blocks = [:mu => 1:pμ, :sigma => (pμ+1):(pμ+pσ)]
    names = [:mu => nmμ, :sigma => nmσ]
    means = Dict(:mu => Xμ * βμ̂)
    obs = Dict(:mu => Vector{Float64}(y))
    scales = Dict(:sigma => exp.(ησ̂))
    # The restricted objective at the mean coefficients in θ, for derivatives and profile
    # intervals: the location–scale negative log-likelihood plus the restriction term.
    function nll_full(θ)
        βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]
        ημ = Xμ * βμ; eσ = Xσ * βσ
        s = zero(eltype(θ))
        @inbounds for i in 1:n
            rr = y[i] - ημ[i]
            s += eσ[i] + 0.5 * rr * rr * exp(-2 * eσ[i])
        end
        return s + const_2pi + 0.5 * profile_bmu(βσ)[4] - 0.5 * pμ * log(2π)
    end
    # #1170: unit-free converged flag, as on the ML route (#983). The Newton step of the
    # restricted objective in SE units replaces the absolute `g_tol` gradient test and the
    # x/f/g OR (#983), and the iteration cap still fails the flag. The other sites are #1050.
    converged = all(isfinite, Hσ) && !Optim.iteration_limit_reached(res) &&
        _unitfree_converged(Hσ, ForwardDiff.gradient(nll_reml, βσ̂))
    fit = DrmFit(fam, blocks, names, θ̂, V, reml_ll, n,
                 converged && !_scale_runoff(scales), means, obs, scales)
    reml_nll = _FitObjectiveGradient(reml_full_nll, reml_full_grad!, nll_full)
    return _withiterations(
        _withreml(_withnll(fit, reml_nll), reml_ll, ml_ll),
        Optim.iterations(res))
end

# ---- accessors -----------------------------------------------------------
"""
    coef(fit::DrmFit)

Estimated coefficients, all parameter blocks concatenated (`coef(fit, :mu)` returns
one block). Extends `StatsAPI.coef`.
"""
coef(fit::DrmFit) = fit.theta
"""
    coefnames(fit::DrmFit)

Coefficient names in the same order as [`coef`](@ref)(`fit`), one string per
element of `fit.theta`. Extends `StatsAPI.coefnames`. Names carry no block
prefix, so they repeat across blocks (for example `"(Intercept)"` for both `mu`
and `sigma`).
"""
function coefnames(fit::DrmFit)
    out = String[]
    sizehint!(out, length(fit.theta))
    for ((_, _), (_, nms)) in zip(fit.blocks, fit.coefnames)
        append!(out, nms)
    end
    length(out) == length(fit.theta) || error("coefnames: internal name/theta length mismatch")
    return out
end
function coef(fit::DrmFit, param::Symbol)
    for (p, r) in fit.blocks
        p === param && return fit.theta[r]
    end
    # A spatial fit with the range fixed at the median distance stores that value outside
    # `theta`: it is returned here (distance scale), but it is not a parameter, so it is not in
    # `coef(fit)`, `vcov`, `stderror`, `dof` or `aic`.
    param === :range && haskey(fit.scales, :spatial_range) && return copy(fit.scales[:spatial_range])
    if param === :range && fit.formula isa DrmFormula && :spatial in _structured_marker_kinds(fit.formula)
        throw(ArgumentError("no parameter range in fit: the spatial range is fixed at the median positive " *
            "pairwise distance between the sites, as in drmTMB, and is not estimated. This fit does not store " *
            "its value; compute it as the median of the positive pairwise distances between the rows of `coords`."))
    end
    throw(ArgumentError("no parameter $param in fit (have $(first.(fit.blocks)))"))
end
"""
    vcov(fit::DrmFit)

Variance–covariance matrix of the estimated coefficients. Extends `StatsAPI.vcov`.
"""
vcov(fit::DrmFit) = _wald_withheld(fit) ? _homtoep_refuse_wald("vcov") : fit.vcov
"""
    nobs(fit::DrmFit)

Number of observations. Extends `StatsAPI.nobs`. Counts every row that entered
the likelihood after missing-value drops, **including rows whose prior weight
is zero**.

This is not `sum(weights(fit))`. Prior weights are not frequency weights:
`weights = 2` on every row doubles each log-likelihood contribution and leaves
`nobs` at the row count, so [`bic`](@ref) can differ from a physically
replicated dataset even when [`loglik`](@ref) and [`aic`](@ref) match (drmTMB
[itchyshin/drmTMB#1863](https://github.com/itchyshin/drmTMB/issues/1863),
[itchyshin/drmTMB#1878](https://github.com/itchyshin/drmTMB/issues/1878)).
[`bic`](@ref) uses the number of rows with prior weight `> 0`, which is
smaller than `nobs` when some weights are zero. [`aicc`](@ref) keeps using
`nobs`.
"""
nobs(fit::DrmFit) = fit.nobs

"""
    fitted(fit; re = :conditional)

Fitted value(s) of the response mean `E[Y]` at the fitted rows, as drmTMB's `fitted()`
defines it: the μ vector for univariate models, `Dict(:mu1=>…, :mu2=>…)` for bivariate
models.

**Random effects (`re`).** The default `re = :conditional` includes the fitted
random-effect modes (the BLUPs for the Gaussian routes, the Laplace or adaptive
quadrature modes for the others), as drmTMB's `fitted()` does. On the Gaussian,
LogNormal and phylo routes, `fitted(fit)` equals drmTMB's `fitted(fit)` on the same
model (1e-6 or better on the cells checked). On the routes that integrate the random
intercept by adaptive quadrature (the default for one `(1 | g)` on Poisson, NegBinomial2,
Binomial, BetaBinomial, Gamma, Beta, Tweedie and CumulativeLogit), the modes come from the
more accurate integration (adaptive quadrature here, a Laplace approximation in drmTMB), so
the fitted values differ by about 1e-4 to 5e-3 on the reference cells checked (Student agreed
to 1e-9 on its one cell, where the group SD is at the boundary). A `marginal = :Laplace` fit with
one `(1 | g)` on Poisson, NegBinomial2, Binomial, Gamma or Beta keeps its modes too; the
Poisson, NegBinomial2 and Binomial values agree with drmTMB to 1e-6 on the cells checked. A Student fit with `marginal = :Laplace` and a SkewNormal fit
with `(1 | g)` keep none, so the default `fitted(fit)` refuses them: call `fitted(fit; re = :zero)` for
the population-level value, or refit the Student model with the default marginal for the conditional
value. `re = :zero` returns the
population-level value, with every random effect at zero: the value `fitted(fit)`
returned before this default changed (it is the value [`predict`](@ref) gives
in-sample on the GLM-type routes). Neither is the marginal mean averaged over the random
effects. A fit without random effects returns the same vector under both settings.
Where a route does not keep the modes needed for the conditional value, the default
throws an `ArgumentError` that names the route and points to `re = :zero`; it never
returns a population-level value under the conditional default. The routes that do
keep them are listed in the news note of the change; they include the single
`relmat(1 | g)`, `animal(1 | g)` and dense `phylo(1 | g)` Gaussian fits and the
`phylo(1 | g)` Laplace fits of Poisson, Binomial, BetaBinomial, NB2, Gamma, Beta and
CumulativeLogit, where the modes are the BLUPs or the inner Laplace modes at the fitted parameters. The
zero-inflated Poisson, zero-inflated NB2 and zero-truncated NB2 fits with one `(1 | g)`
and the `CumulativeLogit` fits with `(1 | g) + (0 + x | g)` or an `sd(g)` formula keep them too: the zero
inflation, the truncation and the category scores are applied at the conditional `μ`
(or linear predictor), as drmTMB does. The Gamma `animal(1 + x | g)` fit with `sigma ~ 1`
and one `sd()` formula each for the intercept and the slope keeps them as well. A Gamma
`animal(1 | g)` fit without an `sd()` formula does not, so the default throws there and
`re = :zero` gives the population value.
The coupled location-scale fits of NegBinomial2 and Gamma, with `(1 | p | g)` on both
the mean and `sigma`, keep them too, and so does a BetaBinomial fit with an `sd(g)` formula on its
mean `(1 | g)` or `(0 + x | g)`. A `marginal = :VA` fit (Poisson, Binomial, NegBinomial2, Gamma,
Beta) keeps the mean of each group's fitted normal approximation, which is also its mode.

**Rows.** Only the rows used in the fit are returned, as in drmTMB: a row whose
response is missing (`missing` / `NaN`) is not in the vector, so `length(fitted(fit))
== nobs(fit)`. Rows dropped for a missing predictor were never in the fit. This is
drmTMB's default missing-data policy ("drop"); its second policy ("include", full-length
values with `NA` for the unused rows) is a planned follow-up and is not implemented here.
`residuals(fit; type = :quantile)` and [`sigma`](@ref) return the same used rows.

For the GLM-type families (Gaussian, Poisson, NegBinomial2, Gamma, Beta, Binomial) the
population value is `g⁻¹(Xβ̂)`. The conditional value is `g⁻¹(Xβ̂ + Zb̂)`.

The families whose mean is not the location parameter `μ` return the unconditional
response mean, exactly as drmTMB does (the component `μ` stays available as
`predict(fit, data)` and `fit.means[:mu]`):

| family | `fitted(fit)` | R `fitted()` |
| --- | --- | --- |
| `LogNormal` | `exp(μ + σ²/2)` (the arithmetic mean) | same (checked against an R fit); bivariate: one such vector per response, as an `n × 2` matrix in drmTMB |
| zero-inflated Poisson / NB2 (`zi`) | `(1 - π) μ` | same (checked against an R fit) |
| zero-truncated NB2, truncated Poisson | `μ / (1 - P(0))` | same (checked against an R fit for NB2 only) |
| hurdle Poisson / NB2 (`hu`) | `(1 - π) μ / (1 - P(0))` | same (checked against an R fit) |
| `ZeroOneBeta` | `(1 - zoi) μ + zoi coi` | same formula (not checked against an R fit) |
| `CumulativeLogit` | expected category score | same formula (not checked against an R fit) |

with `μ` the count or location component, `σ` the log-scale SD for `LogNormal`, and
`P(0)` the untruncated Poisson or NB2 probability of zero. `predict(fit, data;
type = :mean)` is the same population-level quantity at new rows, and
`residuals(fit)` is `y - fitted(fit)` on the same rows and with the same `re`.

The Gaussian `phylo(1 | g)` sparse L-BFGS (the default) and EM routes keep the
conditional mean `Xβ̂ + Sû` and the fixed-effect mean `Xβ̂` separately; `re = :zero` returns
`Xβ̂` there (a LogNormal `phylo` fit returns `exp(Xβ̂ + σ²/2)`).

A fit with a random effect on `sigma` whose family mean depends on `sigma` (`LogNormal`,
zero-truncated and hurdle NB2) has a conditional value only where the `sigma` modes are kept:
the `LogNormal` `sigma ~ ... + (1 | g)` fit returns `exp(μ + σ̂ᵢ²/2)` with the conditional `σ̂ᵢ`.
On the other routes the default throws and `re = :zero` gives the population value.
"""
function fitted(fit::DrmFit; re::Symbol = :conditional)
    _check_fitted_re(re, :fitted)
    haskey(fit.means, :mu) || return _fitted_nonunivariate(fit, re)
    mu = fit.means[:mu]
    mu isa AbstractVector || return mu
    cmu = _fitted_component_mu(fit, re, :fitted)
    # a LogNormal fit with a sigma random effect keeps the conditional sigma: E[Y] = exp(mu + sigma_cond^2 / 2)
    csig = re === :conditional ? get(fit.scales, :cond_fit_sigma, nothing) : nothing
    if csig !== nothing && length(csig) != length(cmu) && haskey(fit.obs, :mu) &&
       length(fit.obs[:mu]) == length(cmu) && count(!isnan, fit.obs[:mu]) == length(csig)
        # the conditional sigma is solved on the rows with an observed response; the rows with a
        # missing response are dropped again by `_fitted_used_rows`, so their entry is never read
        full = ones(length(cmu)); full[.!isnan.(fit.obs[:mu])] .= csig
        csig = full
    end
    return _fitted_used_rows(fit, csig === nothing ? _fitted_mean(fit, cmu) : _fitted_mean(fit, cmu; sigma = csig))
end

function _check_fitted_re(re::Symbol, who::Symbol)
    re in (:conditional, :zero) || throw(ArgumentError(
        "$who: `re` must be :conditional (the default: the fitted random-effect modes are " *
        "included, as drmTMB does) or :zero (population level, every random effect at zero); got :$re"))
    return nothing
end

# Bivariate and other multi-mean fits: `fit.means` is a Dict of per-response
# vectors that already holds the used rows only. A bivariate fit with a
# random or structured effect has no per-row modes recorded, so the conditional
# default refuses instead of returning the population values.
function _fitted_nonunivariate(fit::DrmFit, re::Symbol)
    if re === :conditional && _fit_mean_has_random_term(fit)
        # Bivariate ordinary `(1 | p | g)`: `fit.means` is fixed effects only; the BLUPs sit in
        # `ranef`, so the conditional value is X b + u_g (drmTMB's `fitted()` and `residuals()`).
        _is_biv_ordinary_re_fit(fit) && return _biv_ordinary_re_fitted(fit)
        throw(ArgumentError(_fitted_no_modes_message(fit, :fitted)))
    end
    return fit.means
end

# Rows used in the fit. A univariate route keeps one mean per input row and marks a
# row with a missing response by `NaN` in `fit.obs[:mu]`; drmTMB's `fitted()` returns the
# used rows only (`nobs`).
function _fitted_used_rows(fit::DrmFit, v::AbstractVector)
    haskey(fit.obs, :mu) || return v
    ob = fit.obs[:mu]
    length(ob) == length(v) || return v
    any(isnan, ob) || return v
    return v[.!isnan.(ob)]
end
_fitted_used_rows(fit::DrmFit, v) = v

# Does a right-hand side carry a random, structured or temporal term?
const _RE_TERM_NAMES = (:phylo, :relmat, :animal, :spatial, :temporal, :phylo_interaction)
function _rhs_has_random_term(rhs)
    terms = rhs isa Tuple ? collect(rhs) : Any[rhs]
    for t in terms
        t isa FunctionTerm || continue
        t.f === (|) && return true
        t.f isa Function && nameof(t.f) in _RE_TERM_NAMES && return true
    end
    return false
end

# Does the fitted MEAN (any `mu`, `mu1`, `mu2`) carry a random or structured effect?
# Read off the retained formula; without one, off the coefficient blocks.
function _fit_mean_has_random_term(fit::DrmFit)
    _wald_withheld(fit) && return false     # temporal homtoep: a residual covariance, no modes
    f = fit.formula
    if f isa DrmFormula
        return any(p -> first(p) === :mu && _rhs_has_random_term(last(p)), f.forms)
    elseif f isa BivariateDrmFormula
        return any(p -> first(p) in (:mu1, :mu2) && _rhs_has_random_term(last(p)), f.forms)
    end
    return any(p -> first(p) in (:resd, :recov, :sd, :sd_phylo) ||
                    startswith(String(first(p)), "sdtarget_"), fit.blocks)
end

# Does the fitted `sigma` carry a random effect?
function _fit_sigma_has_random_term(fit::DrmFit)
    f = fit.formula
    f isa DrmFormula || return false
    return any(p -> first(p) === :sigma && _rhs_has_random_term(last(p)), f.forms)
end

# Families whose `E[Y]` depends on `sigma`, so a `sigma` random effect changes `fitted`.
_mean_depends_on_sigma(fit::DrmFit) =
    fit.family isa Union{LogNormal,TruncatedNegBinomial2} ||
    (fit.family isa NegBinomial2 && haskey(fit.scales, :hu))

_population_hint(who::Symbol) = who === :predict ? "call `predict(fit, data)`" : "pass `re = :zero`"

function _fitted_no_modes_message(fit::DrmFit, who::Symbol)
    who === :predict && return "predict: without new data the fitted random-effect modes are " *
           "needed, and this route ($(typeof(fit.family).name.name) fit with a random or structured " *
           "effect) does not keep them per row. Call `predict(fit, data)` for the population-level " *
           "values (random effects at zero)."
    return "$who: the default `re = :conditional` needs the fitted random-effect modes, and this " *
           "route ($(typeof(fit.family).name.name) fit with a random or structured effect) does not " *
           "keep them per row, so the conditional values cannot be computed here. Nothing was " *
           "returned rather than the population-level values under the conditional default. " *
           "Pass `re = :zero` for the population-level values (random effects at zero)."
end

# Recorded modes with one entry for each of the `n` input rows. An AGHQ route solves the modes on
# the rows with an observed response only; the rows with a missing response are dropped again by
# `_fitted_used_rows`, so their entry is never read.
function _modes_per_input_row(fit::DrmFit, eta, n::Int)
    (length(eta) != n && haskey(fit.obs, :mu) && length(fit.obs[:mu]) == n &&
     count(!isnan, fit.obs[:mu]) == length(eta)) || return eta
    full = zeros(n)
    full[.!isnan.(fit.obs[:mu])] .= eta
    return full
end

# The component mean `μ` (the stored `means[:mu]`) at the requested random-effect
# level: `:zero` is the stored population value (or `Xβ̂` on a route that stores the
# conditional mean); `:conditional` adds the recorded modes on the link scale.
function _fitted_component_mu(fit::DrmFit, re::Symbol, who::Symbol)
    mu = fit.means[:mu]
    ra = fit.ranef
    if ra isa LocOnlyRanef && !haskey(fit.scales, :cond_fit_eta_re)
        # sparse / EM Gaussian or LogNormal phylo(1 | g): `means[:mu]` already holds the
        # conditional mean; the fixed-effect linear predictor is kept in `mu_fixed`.
        re === :conditional && return mu
        return fit.family isa LogNormal ? exp.(ra.mu_fixed) : copy(ra.mu_fixed)
    end
    sc = fit.scales
    haskey(sc, :cond_fit_failed) && re === :conditional && throw(ArgumentError(
        "$who: the conditional modes could not be computed at the fitted parameters " *
        "(the inner mode solve failed or was not finite); $(_population_hint(who)) for the population-level values."))
    if haskey(sc, :cond_fit_stored)
        # joint mean + sigma Laplace route: `means[:mu]` is already conditional
        re === :conditional && return mu
        haskey(sc, :cond_fit_eta_re) || throw(ArgumentError(_fitted_no_modes_message(fit, who)))
        lk0 = _fitted_link(fit.family)
        lk0 === nothing && throw(ArgumentError(_fitted_no_modes_message(fit, who)))
        return [lk0[2](lk0[1](mu[i]) - sc[:cond_fit_eta_re][i]) for i in eachindex(mu)]
    end
    re === :zero && return mu
    eta = haskey(sc, :cond_fit_eta_re) ? sc[:cond_fit_eta_re] :
          haskey(sc, :cond_eta_re) ? sc[:cond_eta_re] : nothing
    sigma_blocks = _fit_sigma_has_random_term(fit) && _mean_depends_on_sigma(fit) &&
                   !haskey(sc, :cond_fit_sigma)
    sigma_blocks && throw(ArgumentError(
        "$who: this fit has a random effect on `sigma` and its mean depends on `sigma`, " *
        "and the `sigma` modes are not kept per row. $(uppercasefirst(_population_hint(who))) for the population-level values."))
    if eta === nothing
        _fit_mean_has_random_term(fit) && throw(ArgumentError(_fitted_no_modes_message(fit, who)))
        return mu                                   # no random effect on the mean: nothing to add
    end
    eta = _modes_per_input_row(fit, eta, length(mu))
    length(eta) == length(mu) || throw(ArgumentError(
        "$who: internal error, the recorded conditional contribution has $(length(eta)) rows but the fit has $(length(mu))."))
    if fit.family isa CumulativeLogit
        return _cumulative_score(sc[:ordinal_eta] .+ eta, sc[:ordinal_cuts], length(sc[:ordinal_cuts]) + 1)
    end
    if fit.family isa ZeroOneBeta && all(k -> haskey(sc, k), (:beta_mu, :zoi, :coi))
        # the stored `mu` is the mixture mean; the modes act on the logit of the Beta component
        bm, zo, co = sc[:beta_mu], sc[:zoi], sc[:coi]
        return [(1 - zo[i]) * _logistic(log(bm[i] / (1 - bm[i])) + eta[i]) + zo[i] * co[i] for i in eachindex(mu)]
    end
    lk = _fitted_link(fit.family)
    lk === nothing && throw(ArgumentError(_fitted_no_modes_message(fit, who)))
    return [lk[2](lk[1](mu[i]) + eta[i]) for i in eachindex(mu)]
end


# E[Y] from the component parameters. `mu` is the response-scale component mean
# (`exp(η)` for LogNormal, the count mean for count families); `sigma`, `zi` and
# `hu` are per-row vectors or `nothing`. Mirrors drmTMB `drm_fitted_response()` /
# `predict(type = "mean")`. Families whose mean is `μ` return `mu` unchanged.
function _mean_from_parameters(fam, mu, sigma, zi, hu)
    if fam isa LogNormal
        return sigma === nothing ? mu : mu .* exp.(sigma .^ 2 ./ 2)
    elseif fam isa Union{Poisson,NegBinomial2,TruncatedPoisson,TruncatedNegBinomial2}
        zi === nothing || return (1 .- zi) .* mu
        truncated = hu !== nothing || fam isa Union{TruncatedPoisson,TruncatedNegBinomial2}
        truncated || return mu
        p0 = if fam isa Union{Poisson,TruncatedPoisson}
            exp.(-mu)
        else
            s2 = sigma .^ 2
            exp.(-log1p.(mu .* s2) ./ s2)             # NB2 P(0) = (1 + σ²μ)^(-1/σ²)
        end
        m = mu ./ max.(1 .- p0, eps())
        return hu === nothing ? m : (1 .- hu) .* m
    end
    return mu
end

# Stored-value version: the fitters keep the component mean in `means[:mu]`
# (`simulate`, `marginal_parameters` and the bridge read it), so E[Y] is built
# from it and the stored `scales`.
function _fitted_mean(fit::DrmFit, mu = fit.means[:mu]; sigma = nothing)
    mu isa AbstractVector || return mu
    sc = fit.scales
    return _mean_from_parameters(fit.family, mu, sigma === nothing ? get(sc, :sigma, nothing) : sigma,
                                 get(sc, :zi, nothing), get(sc, :hu, nothing))
end

include("drmtmb_draws.jl")

"""
    residuals(fit; type = :response, rule = :native, rng = Random.default_rng(),
              re = :conditional, quantile_reference = :marginal)
    residuals(fit; rule = :drmtmb, type = :quantile, seed = nothing, nsim = 1)
    residuals(fit, :pearson; rule = :drmtmb)

Model residuals. With `rule = :drmtmb` on a univariate fit, quantile residuals
condition on fitted group effects. For discrete outcomes,
`residuals(fit; type=:quantile, rule=:drmtmb, seed=42, nsim=2)` uses R seeds 42
and 43. One draw returns a vector and multiple draws return one column per draw.
Continuous residuals repeat across columns. Pearson and quantile residuals mask
zero-weight rows. See [`simulate`](@ref) for supported fits and the seed range.
Use `rng` only with the native rule. For a bivariate Gaussian fit,
`rule = :drmtmb` gives Pearson residuals only (below).

With the default `rule = :native`, `type` selects the kind:

- `:response` (default): raw response residuals, `y − fitted(fit; re)` on the used
  rows, so `residuals(fit)` has the length and the random-effect level of
  [`fitted`](@ref): with the default `re = :conditional` the fitted random-effect modes
  are removed (as drmTMB's `residuals()` does), and `re = :zero` gives the population-level
  residuals `y − Xβ̂` that `residuals(fit)` returned before the default changed. A fit with
  a missing response has `nobs` residuals, not one per input row, for all types
  (`type = :quantile` and `type = :pearson` also return the used rows only). `re` applies to
  `type = :response` only; `type = :quantile` and `type = :pearson` with any `re` other than
  the default throw an `ArgumentError`.
- `:quantile` — standardised residuals. Outside `temporal()` fits these are
  randomized quantile residuals (Dunn & Smyth; DHARMa / glmmTMB style): for
  observation `i` with reference distribution `F_i`, `r_i = Φ⁻¹(u_i)`, where
  `u_i` is the (randomized, for discrete families) probability-integral
  transform of `y_i`. Univariate only.

  **Marginal default vs drmTMB conditional (#1101, decisions 25 Oct and 17 Nov 2026).** The
  default reference distribution integrates ordinary mean random intercepts out
  (marginal / population-level PIT). drmTMB's `residuals(type = "quantile")`
  evaluates the conditional distribution at fitted random-effect modes instead,
  so the two packages differ by design on structured-mean and `(1 | g)` fits
  even when log-likelihood and coefficients agree. Pass
  `quantile_reference = :plugin` for the drmTMB-style conditional residual where
  modes are available; see the *Quantile residuals (PIT)* manual page.

What a correct model implies depends on the route:

- **no random effect**: `F_i` is the fitted distribution, and the `r_i` are
  approximately i.i.d. standard normal (zero-inflated and hurdle count fits
  included: their PIT uses the whole mixture CDF, below);
- **one random intercept**: `F_i` integrates it out over its fitted SD
  (32-node Gauss–Hermite), so each `r_i` is approximately standard normal,
  but residuals of one group stay correlated. **On the mean**, this covers
  any lone mean random intercept, including a `phylo()` or `relmat()` term;
  the fitted SD `σ̂_b` is used as every observation's random-effect SD, which
  matches the model when the relatedness matrix has a unit diagonal (for
  example an ultrametric tree of height 1). The 32-node rule is accurate to
  about 1e-6 in `r_i` while `σ̂_b / σ̂ ≤ 2`, but its error grows beyond that
  (6e-3 at 4, 0.12 at 10). The default sparse / EM Gaussian `phylo(1 | g)`
  route is exact instead: `F_i` is the closed-form marginal
  `N(x_i'β̂, σ̂² + σ̂_b² C_ii)`, centred on the fixed-effect mean, with the
  tip's own variance `C_ii` from the tree (#995, #996). **On the scale**, for a Gaussian
  `sigma ~ 1 + (1 | g)`, `F_i` mixes `N(μ_i, (σ_i e^b)²)` over
  `b ~ N(0, τ̂²)`, with `σ_i` the fixed-effect scale. When `τ̂` is moderate
  or large these residuals can be under-dispersed (SD below 1) even under a
  correct model, because the default `marginal = :LA` fit integrates the
  log-σ intercept on a fixed prior-scale grid that loses accuracy as the SD
  grows; refitting with `marginal = :AGHQ` is the check. drmTMB's quantile
  residuals for these fits condition on the fitted modes instead;
- **random-effect SD regression** (`sd(g, …) ~ …` with a slope or correlated block:
  ordinary q2 / q3 / q4, relmat / animal / phylo / spatial q2, labelled
  `(1 + x | p | g)`, the Gamma / NB2 two-field routes, and the joint mean + `sigma`
  routes): `F_i` is the fitted distribution at the Laplace modes of the random
  effects at the fitted parameters, as in drmTMB (whose `fitted_distribution()` uses
  the fitted-row parameters, modes included). The residuals are therefore not
  marginally standard normal: their SD is below 1 (about 0.8-1 on the test
  fixtures). `fitted(fit)` is conditional where the route keeps the modes (see
  [`fitted`](@ref)). Exception: the Gamma `animal(1 + x | g)` fit with one `sd()` formula
  each for the intercept and the slope has conditional `fitted(fit)`, but its default
  quantile residuals are judged with the random effects set to 0, as in the next item;
  `quantile_reference = :plugin` uses the modes;
- **other random-effect shapes** (crossed, correlated slopes, a lone random slope
  `(0 + x | g)`, a mean and a
  `sigma` intercept together) and CumulativeLogit fits: judged with the
  random effects set to 0. The group-level variation then stays in the
  residuals, so under a correct model they are over-dispersed (SD above 1)
  and a QQ plot that bends away from the line is not by itself evidence of
  misfit;
- **`temporal()` AR1 / OU, and the paired `phylo()` + OU fit**: residuals
  conditional on the fitted modes (below). They are not PIT residuals, and
  their variance is below 1 even when the model is true;
- **`temporal()` homogeneous Toeplitz**: whitened residuals (below),
  approximately i.i.d. standard normal.

The far tail differs by family. Continuous families are not clipped at
`±8.126`: a Gaussian residual of 13.6 σ̂ is reported as 13.6, and the other
continuous families invert the smaller tail probability, so `|r_i|` is capped
(at about 37.5) only when that probability underflows. Discrete, ordinal and
atom-mixture families clamp `u_i` to `[eps, 1 − eps]`, so for them
`|r_i| ≤ 8.126`. The `temporal()` routes do not clamp.

Quantile residuals are implemented for every DRModels.jl response family except
Tweedie (no closed-form CDF in `Distributions.jl`) and SkewNormal:

- **continuous** (PIT `u_i = F(y_i)`, no RNG): Gaussian, Student-t, LogNormal,
  Gamma, Beta;
- **discrete, randomized** (`u_i = F(y_i−1) + (F(y_i) − F(y_i−1))·U`,
  `U ~ Uniform(0,1)` drawn from `rng`): Poisson, TruncatedPoisson,
  NegBinomial2, TruncatedNegBinomial2, Binomial, BetaBinomial,
  CumulativeLogit (ordinal);
- **atomic** (point-mass mixture; the mass is randomized across): ZeroOneBeta.

Zero-inflated Poisson / NegBinomial2 (`zi ~ …`) and hurdle Poisson / NegBinomial2 (`hu ~ …`) fits are
randomized within the jumps of the whole mixture CDF, zero part included:
`F(y) = π + (1 − π)·F_c(y)` with zero-inflation probability `π`, and
`F(0) = p₀`, `F(y) = p₀ + (1 − p₀)·F_t(y)` for `y ≥ 1` with hurdle probability
`p₀`, where `F_c` is the count CDF at the fitted count mean and `F_t` its
zero-truncated CDF.

The per-family parameter → distribution map lives in `_conditional_dist`
(reused by future `simulate`/PIT checks). Tweedie and SkewNormal throw an
`ArgumentError`.

By default, `type = :pearson` returns `(y − E[Y]) / √Var[Y]` with the mean and variance of the fitted
distribution of each observation, as drmTMB's `residuals(fit, type = "pearson")`. It is
implemented for fixed-effect fits of the families for which drmTMB defines it: Gaussian,
Student, SkewNormal, LogNormal, Gamma, Tweedie, Beta, ZeroOneBeta, Binomial, BetaBinomial,
CumulativeLogit, Poisson, NegBinomial2 and TruncatedNegBinomial2, with zero-inflation
(`zi`) and hurdle (`hu`) parts included in the mean and variance. Four families follow
drmTMB's own scale:

- `Student()`: `(y − μ̂) / σ̂` with `σ̂` the fitted t scale, not the SD `σ̂√(ν̂ / (ν̂ − 2))`;
- `LogNormal()`: `(log y − μ̂) / σ̂` on the log scale;
- `Binomial()` and `BetaBinomial()`: the proportion of successes minus `p̂`, over the SD of
  that proportion;
- `CumulativeLogit()`: the category number `1, …, K` as a score, minus its fitted mean, over
  its fitted SD.

`TruncatedPoisson()` (drmTMB has no such residual), bivariate fits, random effects and
structured or temporal terms throw an `ArgumentError` that names the family. A diagonal
`meta_V(v)` without a random effect is a fixed-effect fit and is supported. The result has
one entry per kept row, as for `:response` and `:quantile` and as in drmTMB: rows dropped for
a missing response are not returned.

For fixed-effect bivariate Gaussian ML fits, use
`residuals(fit; type=:pearson, rule=:drmtmb)` to whiten each pair in response
order. The two columns use the Cholesky factor of the total covariance,
including any known sampling covariance. Zero-weight rows return two
`missing` values. The native Pearson rule still requires a univariate fit.

`temporal()` fits (as drmTMB's Pearson residuals; for AR1 and OU, drmTMB's
quantile residuals are the same numbers):

- AR1 and OU, with or without `(1 | id)` or a paired `phylo()` term, are
  **conditional on the fitted modes**:
  `(y_i − x_iᵀβ̂ − b̂_id − ŝ_i) / σ̂`, where `ŝ_i` is the temporal mode
  (`ranef(fit)[id]`) and `b̂_id` the `(1 | id)` or phylogenetic mode. This is
  the estimated residual noise `E[ε_i | y] / σ̂`, after the fitted temporal
  path: it is not whitened against the marginal covariance, and its variance
  is below 1 even when the model is true. At a residual-SD boundary
  (`sigma_ratio` among `check_drm(fit).temporal_boundary.findings`) the
  temporal path absorbs the data: σ̂ → 0 drives these residuals toward 0, so
  they cannot reveal outliers there. Check `check_drm(fit).temporal_boundary`
  before reading them.
- Homogeneous Toeplitz is the whitened `L⁻¹(y − Xβ̂)`, with `L` the Cholesky
  factor of each series' `σ̂²R̂`: there are no modes to condition on.
  drmTMB's `type = "quantile"` residuals for this structure are not whitened
  (`(y − Xβ̂)/σ̂`), so compare with its `type = "pearson"`.

`type = :response` is `y − fitted(fit)` (see [`fitted`](@ref)); on these temporal fits
`fitted(fit)` includes the fitted temporal path, as drmTMB's `fitted()` does, so the
response residuals are the conditional ones. `re = :zero` gives `y − Xβ̂`.

`quantile_reference` (only `type = :quantile`) chooses how a mean random effect enters the
quantile residual. `:marginal` (the default, unchanged) averages the random effect out of the
reference distribution (the σ_b-marginal PIT). `:plugin` is drmTMB's `residuals(type = "quantile")`:
the reference distribution is the family CDF at the fitted-row parameters with the random-effect
modes plugged in (the same mean as `fitted(fit)`), with no averaging. Without a random effect on
the mean the two agree. `:plugin` throws where the modes are not kept per row (as `fitted(fit)`
does), for a random effect on `sigma`, and for `ZeroOneBeta` / `CumulativeLogit` with a random effect.
AR1 / OU fits are already plug-in under both settings.
"""
function residuals(fit::DrmFit; type = :response, rule = :native, seed = nothing,
                   nsim = 1, kwargs...)
    # Bivariate fits keep their own `rule = :drmtmb` route (paired Pearson residuals).
    if rule === :drmtmb && !haskey(fit.means, :mu1)
        isempty(kwargs) || throw(ArgumentError("drmTMB residuals take only `type`, `seed` and `nsim`"))
        return _drmtmb_residuals(fit, type, seed, nsim)
    end
    rule === :native || rule === :drmtmb ||
        throw(ArgumentError("residuals: rule must be :native or :drmtmb"))
    seed === nothing && nsim === 1 || throw(ArgumentError(
        "`seed` and `nsim` require `rule=:drmtmb` on a univariate fit. Use `rng` for native residuals."))
    return _residuals_native(fit; type, rule, kwargs...)
end

function _residuals_native(fit::DrmFit; type = :response, rng = Random.default_rng(),
                           re::Symbol = :conditional, quantile_reference::Symbol = :marginal,
                           rule = :native)
    if rule === :drmtmb
        type in (:pearson, "pearson") || throw(ArgumentError(
            "residuals: the drmTMB rule supports bivariate Gaussian Pearson residuals"))
        re === :conditional && quantile_reference === :marginal || throw(ArgumentError(
            "residuals: re and quantile_reference do not apply to Pearson residuals"))
        return _biv_pearson_residuals(fit)
    end
    if type === :response
        _check_fitted_re(re, :residuals)
        if haskey(fit.means, :mu)
            fv = fitted(fit; re)
            fv isa AbstractVector || return fit.obs[:mu] .- fv
            ob = fit.obs[:mu]
            length(ob) == length(fv) || (ob = ob[.!isnan.(ob)])
            return ob .- fv
        end
        fv = fitted(fit; re)
        return Dict(k => fit.obs[k] .- fv[k] for k in keys(fit.means))
    elseif type === :quantile
        quantile_reference in (:marginal, :plugin) || throw(ArgumentError(
            "residuals: `quantile_reference` must be :marginal (default) or :plugin (got :$quantile_reference)"))
        re === :conditional || throw(ArgumentError(
            "residuals: `re = :$re` only applies to `type = :response`; quantile residuals have one " *
            "definition per route and do not take a random-effect level (leave `re` at its default)."))
        # homtoep: the observations of a series are jointly σ²R, so the
        # standardised residuals are the whitened L⁻¹ r (drmTMB's Pearson
        # residuals), not (y − μ̂)/σ.
        _wald_withheld(fit) && return _on_used_rows(fit, _homtoep_whiten(fit))
        # AR1 / OU (and the paired phylo() + OU fit): drmTMB's residual is
        # conditional on the fitted modes, (y − Xβ̂ − modes)/σ̂.
        _is_temporal_fit(fit) && return _on_used_rows(fit, _temporal_conditional_residuals(fit))
        return _quantile_residuals(_used_rows_view(fit), rng; reference = quantile_reference)
    elseif type === :pearson
        re === :conditional || throw(ArgumentError(
            "residuals: `re = :$re` only applies to `type = :response`; Pearson residuals are " *
            "fixed-effect only and do not take a random-effect level (leave `re` at its default)."))
        quantile_reference === :marginal || throw(ArgumentError(
            "residuals: `quantile_reference = :$quantile_reference` only applies to `type = :quantile`."))
        return _pearson_residuals(_used_rows_view(fit))
    else
        throw(ArgumentError("residuals: `type` must be :response, :quantile or :pearson (got :$type)"))
    end
end

residuals(fit::DrmFit, type; kwargs...) = residuals(fit; type, kwargs...)

function _biv_pearson_residuals(fit)
    V = _biv_sampling_covariance(fit)
    e = residuals(fit)
    s1, s2, rho = (fit.scales[k] for k in (:sigma1, :sigma2, :rho12))
    if V !== nothing
        all(isfinite, e[:mu1]) && all(isfinite, e[:mu2]) || throw(ArgumentError(
            "Pearson residuals with sampling covariance require both responses on every row"))
        cov12 = V.cov12 .+ rho .* s1 .* s2
        s1 = hypot.(s1, sqrt.(V.v1))
        s2 = hypot.(s2, sqrt.(V.v2))
        rho = cov12 ./ (s1 .* s2)
    end
    # Forward substitution for each 2 x 2 block. With only response 2
    # observed its marginal standardisation is already the whole solve.
    z = hcat(e[:mu1] ./ s1, e[:mu2] ./ s2)
    w = weights(fit)
    for i in eachindex(rho)
        if w !== nothing && iszero(w[i])
            z[i, :] .= NaN
        elseif !isnan(z[i, 1])
            r = rho[i]
            z[i, 2] = (z[i, 2] - r * z[i, 1]) / sqrt((1 - r) * (1 + r))
        end
    end
    return any(isnan, z) ? map(x -> isnan(x) ? missing : x, z) : z
end

# Shared predicate: `fit.scales` keys that are fit context or bookkeeping, not
# fitted distributional parameters. Used by `sigma()`, `_bridge_dpars`, and
# `simulate(newdata)` so those loops stay in step. `:spatial_range` is the fixed
# median distance of a coordinate spatial kernel (not estimated; `coef(fit, :range)`
# and `summary` read it). It is not a scale.
# Keys in `fit.scales` that are bookkeeping / context, not fitted dispersion.
# Shared by `sigma()`, `simulate(newdata)`, and the R bridge export.
function _scales_bookkeeping_key(k::Symbol)
    k === :spatial_range && return true
    k in (:q2_restarts, :sd, :sd_group, :sd_group_index, :aghq_nodes, :trials,
          :cond_blup_unavailable, :cond_logsd_wall, :optimizer_logsd_bound,
          :zi_eta_boundary, :centring_map, :nb2_poisson_limit,
          :sigma_fixed, :sigma_random_effect,
          :sigma_random_effect_slope, :sigma_group_index,
          :sigma_population, :mu_population,
          :eta_rho12, :rho12_guard, :eta_nu, :response_included,
          :reml_fd_zero_fill, :va_inner_ratio) && return true
    k in _COND_FIT_KEYS && return true
    k in _CLAMP_KEYS && return true
    startswith(String(k), "sdtarget_") && return true
    startswith(String(k), "cond_") && return true
    return false
end
_sigma_internal_key(k::Symbol) = _scales_bookkeeping_key(k)

"""
    sigma(fit)

Fitted scale / dispersion. Returns the per-observation fitted scale(s) computed
at the MLE — drmTMB's `sigma()`.

- Univariate location–scale with a single scale (`:sigma`): the `σ_i` vector
  (`exp.(Xσ·β̂_σ)` on the response scale; for meta-analysis `√(vᵢ + τ²)`).
- Bivariate co-scale: `Dict(:sigma1 => …, :sigma2 => …)`.
- Families with no separately fitted scale stored (e.g. Poisson, whose variance
  is fixed by the mean, and Binomial and CumulativeLogit): returns an empty
  `Dict` — there is no free dispersion. Per-row context stored with the fit (the
  Binomial trials, the cumulative-logit linear predictor and cut points) is never
  returned. Beta-binomial returns its `σ_i` vector.

Random effects on sigma: the two engines store different things, and this returns what is stored.
- Population-level (random effects set to zero), `exp.(Xσ·β̂_σ)`: the single Gaussian `sigma ~ ... + (1 | g)`
  route, the same-group mean + sigma route, and the constant-SD sigma routes of
  `src/sigma_ranef_blocks_laplace.jl` (LogNormal, Gamma, NegBinomial2 and BetaBinomial `sigma ~ ... + (1 | g)`;
  Gaussian sigma `(0 + x | g)`, `(1 + x | g)`, `(1 | g) + (1 | h)`, and mean `(1 | g)` with sigma `(1 | h)` on a
  different group). `fitted`, `residuals` (including quantile residuals, which are therefore not N(0, 1) when the
  sigma random effects are large) and `simulate(...; re = :zero)` use these population values too.
- Conditional plug-in scale at the fitted modes: the sd-formula engines (`sd(g, sigma) ~ ...`, e.g.
  `gaussian_sigma_sd_laplace.jl`) and the BetaBinomial sigma-axis random-intercept route.
  `ranef(fit)` exposes the modes; `predict_parameters()` reports the population-level sigma predictor and the
  separate `:sd` prediction for its random-effect SD.

A fit with a missing response returns the scale of the rows used only (length `nobs(fit)`),
as [`fitted`](@ref) does; the R bridge payload keeps one value per input row.

For the population-level scale *coefficients* (on the working/log scale) use
`coef(fit, :sigma)` instead.
"""
sigma(fit::DrmFit) = _on_used_rows(fit, _sigma_all_rows(fit))

# Rows used in the fit. A route that keeps one value per INPUT row marks a row with a missing
# response by `NaN` in `fit.obs[:mu]`; drmTMB returns the used rows only (`nobs`). `_on_used_rows`
# drops the other rows from a per-row vector (or from each per-row vector of a Dict), and leaves
# anything that is not one value per input row untouched. The R bridge payload keeps all input rows
# and calls `_sigma_all_rows` directly (`src/bridge.jl`).
function _used_row_mask(fit::DrmFit)
    haskey(fit.obs, :mu) || return nothing
    ob = fit.obs[:mu]
    ob isa AbstractVector || return nothing
    any(isnan, ob) || return nothing
    return .!isnan.(ob)
end
function _on_used_rows(fit::DrmFit, v::AbstractVector)
    m = _used_row_mask(fit)
    (m === nothing || length(v) != length(m)) && return v
    return v[m]
end
function _on_used_rows(fit::DrmFit, d::AbstractDict)
    _used_row_mask(fit) === nothing && return d
    return Dict(k => _on_used_rows(fit, v) for (k, v) in d)
end
_on_used_rows(fit::DrmFit, x) = x

# The same fit with every per-row vector of `means`, `obs` and `scales` cut to the rows used, so a
# routine that loops over the rows (the quantile residuals) never meets a row with a missing response.
# A vector that already has one value per used row (a route that kept the used rows only) is left as it is.
# `fit` itself is returned when no response is missing.
function _used_rows_view(fit::DrmFit)
    m = _used_row_mask(fit)
    m === nothing && return fit
    cut(v) = v isa AbstractVector && length(v) == length(m) ? v[m] : v
    cutd(d) = typeof(d)(k => cut(v) for (k, v) in d)
    return DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov, fit.loglik, fit.nobs,
                  fit.converged, cutd(fit.means), cutd(fit.obs), cutd(fit.scales), fit.formula, fit.nll,
                  fit.nllgrad, fit.ranef, fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal,
                  fit.phylo_penalty, fit.penalty, fit.iterations, fit.phylo_scale, fit.uncertainty, fit.geometry)
end

function _sigma_all_rows(fit::DrmFit)
    # A predictor-dependent random-effect SD fit (`sd(g) ~ ...`) also keeps
    # internal/context entries in `fit.scales` (direct random-effect SDs,
    # quadrature settings, Binomial trials). For those fits the public `sigma()`
    # contract is the fitted residual scale only. Every other fit returns its
    # whole scale table, as before (e.g. `:zi`, `:nu`, `:sigma1`/`:sigma2`).
    sd_route = haskey(fit.scales, :sd_group) || haskey(fit.scales, :sd)
    # The cumulative-logit linear predictor and cut points are not scales. They stay
    # out of `_scales_bookkeeping_key` because `simulate(newdata)` rebuilds them.
    context_keys = (:ordinal_eta, :ordinal_cuts)
    ks = sort!(sd_route ? [k for k in keys(fit.scales) if k in (:sigma, :sigma1, :sigma2)] :
                          [k for k in keys(fit.scales) if !_sigma_internal_key(k) && !(k in context_keys)])
    has_context = length(ks) != length(fit.scales)
    isempty(ks) && return Dict{Symbol,Vector{Float64}}()
    (length(ks) == 1 && ks[1] === :sigma) && return fit.scales[:sigma]
    return (sd_route || has_context) ? Dict(k => fit.scales[k] for k in ks) : fit.scales
end

"""
    corpairs(fit; format = :default)

Fitted between-response residual correlation(s) — drmTMB's `corpairs()`.

With the default `format = :default`:
- For a bivariate co-scale model this returns the per-observation
  `ρ12 = RHO_GUARD * tanh(Xρ·β̂_ρ)` (`Vector{Float64}`, constant when `rho12 ~ 1`,
  varying when `rho12 ~ x`).
- Univariate models have no between-response correlation and return an empty `Dict`.

With `format = :table`, returns a `Tables.jl`-compatible column table (`NamedTuple`
of vectors) with the exact 22 columns, names, and order of drmTMB's `corpairs()`
output: `level`, `group`, `block`, `from_dpar`, `to_dpar`, `from_coef`, `to_coef`,
`from_response`, `to_response`, `class`, `parameter`, `estimate`, `min`, `max`,
`n_values`, `link_estimate`, `link_min`, `link_max`, `modelled`, `constant`,
`Symbol("conf.status")`, and `interval_source`. Fits with no reported correlation
return a zero-row table with those 22 columns. For a univariate Gaussian fit with a
correlated group block, `y ~ x + (1 + x | g)`, the table has one `level = "group"` row per
block with the fitted intercept-slope correlation,
`C[1,2] / sqrt(C[1,1] * C[2,2])` for `C = vc(fit)[:g]`; only the table reports it.

With `format = :table`, optional filters mirror `drmTMB::corpairs()`: `level`,
`group`, `block`, and `class` each accept a `String`, `Symbol`, or collection of
strings/symbols (with `class` accepting drmTMB's location aliases
`"location-location"` → `"mean-mean"`, `"location-scale"` → `"mean-scale"`, and
`"location-slope"` → `"mean-slope"`). Set `conf_int = true` (with `conf_level = 0.95`,
`method = :profile`) to append `profile_target`, `Symbol("conf.low")`,
`Symbol("conf.high")`, `Symbol("conf.level")`, and `Symbol("conf.method")` (27 columns)
and compute profile-likelihood intervals for constant residual `rho12` and univariate
Gaussian correlated `(1 + x | g)` blocks; unsupported derived targets receive
`conf.status = "derived_interval_unavailable"` and `NaN` bounds.

For the random-effect covariance itself, see [`vc`](@ref).
"""
function corpairs(fit::DrmFit;
                  format::Symbol = :default,
                  level = nothing,
                  group = nothing,
                  block = nothing,
                  class = nothing,
                  conf_int::Bool = false,
                  conf_level::Real = 0.95,
                  method::Symbol = :profile)
    format in (:default, :table) || throw(ArgumentError(
        "corpairs: `format` must be :default or :table; got $(repr(format))"))
    has_table_opts = (level !== nothing || group !== nothing ||
                      block !== nothing || class !== nothing || conf_int)
    if format === :default
        has_table_opts && throw(ArgumentError(
            "corpairs: filter and interval options (`level`, `group`, `block`, " *
            "`class`, `conf_int`) require `format = :table`."))
        haskey(fit.scales, :rho12) && return fit.scales[:rho12]
        return Dict{Symbol,Vector{Float64}}()
    end
    method === :profile || throw(ArgumentError(
        "corpairs: only `method = :profile` is supported for correlation-pair intervals; " *
        "got $(repr(method))."))
    conf_level isa Bool && throw(ArgumentError(
        "corpairs: `conf_level` must be a finite real number strictly between 0 and 1; got Bool."))
    cl = Float64(conf_level)
    (isfinite(cl) && 0.0 < cl < 1.0) || throw(ArgumentError(
        "corpairs: `conf_level` must be strictly between 0 and 1; got $(conf_level)."))

    lvl_set = _corpairs_filter_set(level, "level")
    grp_set = _corpairs_filter_set(group, "group")
    blk_set = _corpairs_filter_set(block, "block")
    cls_set = _corpairs_filter_set(class, "class"; aliases = _CORPAIRS_CLASS_ALIASES)

    tbl = _corpairs_table(fit)
    tbl = _corpairs_filter_table(tbl, lvl_set, grp_set, blk_set, cls_set)
    conf_int || return tbl
    return _corpairs_attach_profile_ci(fit, tbl, cl)
end

const _CORPAIRS_TABLE_COLS = (
    :level, :group, :block, :from_dpar, :to_dpar,
    :from_coef, :to_coef, :from_response, :to_response,
    :class, :parameter,
    :estimate, :min, :max, :n_values,
    :link_estimate, :link_min, :link_max,
    :modelled, :constant,
    Symbol("conf.status"), :interval_source,
)

const _CORPAIRS_CI_TABLE_COLS = (
    _CORPAIRS_TABLE_COLS...,
    :profile_target, Symbol("conf.low"), Symbol("conf.high"),
    Symbol("conf.level"), Symbol("conf.method"),
)

const _CORPAIRS_CLASS_ALIASES = Dict{String,String}(
    "location-location" => "mean-mean",
    "location-scale" => "mean-scale",
    "scale-location" => "mean-scale",
    "location-slope" => "mean-slope",
    "slope-location" => "mean-slope",
)

function _corpairs_filter_set(val, name::AbstractString; aliases = nothing)
    val === nothing && return nothing
    raw = if val isa AbstractString || val isa Symbol
        String[String(val)]
    elseif val isa AbstractVector || val isa Tuple
        out = String[]
        for v in val
            (v isa AbstractString || v isa Symbol) || throw(ArgumentError(
                "corpairs: `$name` elements must be String or Symbol; got $(typeof(v))."))
            push!(out, String(v))
        end
        out
    else
        throw(ArgumentError(
            "corpairs: `$name` must be nothing, a String/Symbol, or a collection of " *
            "Strings/Symbols; got $(typeof(val))."))
    end
    if aliases !== nothing
        raw = [get(aliases, s, s) for s in raw]
    end
    return Set{String}(raw)
end

function _corpairs_filter_table(tbl, lvl_set, grp_set, blk_set, cls_set)
    (lvl_set === nothing && grp_set === nothing &&
     blk_set === nothing && cls_set === nothing) && return tbl
    n = length(tbl.estimate)
    keep = Int[]
    @inbounds for i in 1:n
        lvl_set !== nothing && !(tbl.level[i] in lvl_set) && continue
        grp_set !== nothing && (ismissing(tbl.group[i]) || !(tbl.group[i] in grp_set)) && continue
        blk_set !== nothing && (ismissing(tbl.block[i]) || !(tbl.block[i] in blk_set)) && continue
        cls_set !== nothing && !(tbl.class[i] in cls_set) && continue
        push!(keep, i)
    end
    return NamedTuple{_CORPAIRS_TABLE_COLS}(Tuple(getfield(tbl, c)[keep] for c in _CORPAIRS_TABLE_COLS))
end

# 1-D safeguarded bisection / secant root finder on a bracket [a, b] where fa <= 0 <= fb.
function _corpairs_bisect_root(f, a::Float64, b::Float64, fa::Float64, fb::Float64;
                               xtol::Float64 = 1e-7, ftol::Float64 = 1e-7, maxiter::Int = 60)
    lo, hi = a, b
    flo, fhi = fa, fb
    for _ in 1:maxiter
        if abs(hi - lo) <= xtol * (1.0 + abs(lo) + abs(hi))
            return 0.5 * (lo + hi)
        end
        # Try secant inside (lo, hi), fall back to midpoint if too close to edge.
        mid = 0.5 * (lo + hi)
        if isfinite(flo) && isfinite(fhi) && fhi != flo
            sec = lo - flo * (hi - lo) / (fhi - flo)
            if isfinite(sec) && min(lo, hi) + 0.1 * abs(hi - lo) < sec < max(lo, hi) - 0.1 * abs(hi - lo)
                mid = sec
            end
        end
        fm = f(mid)
        if !isfinite(fm)
            mid = 0.5 * (lo + hi)
            fm = f(mid)
            isfinite(fm) || return NaN
        end
        abs(fm) <= ftol && return mid
        if fm <= 0.0
            lo, flo = mid, fm
        else
            hi, fhi = mid, fm
        end
    end
    return 0.5 * (lo + hi)
end

# Profile the 2x2 intercept-slope correlation of a univariate Gaussian `(1 + x | g)` fit
# directly against `fit.nll`, holding `rho = _CORPAIRS_LINK_GUARD * tanh(eta)` fixed while
# optimizing all remaining parameters freely (including both random-effect log SDs).
# Returns `(supported::Bool, ci)` where `supported = true` means a profileable group
# correlation block was matched (so `ci === nothing` indicates a profile failure such as a
# boundary fit rather than an unsupported derived target).
function _corpairs_profile_group_cor(fit::DrmFit, grp::AbstractString, conf_level::Float64)
    fit.nll === nothing && return (false, nothing)
    (_is_fixed_prior_fit(fit) && fit.estim_method === :MAP) && return (false, nothing)

    # Case 1: direct correlation coordinate in `_corr_theta_decode` (e.g. (1 + x | g) + (1 | h))
    corr_theta = _corr_theta_decode(fit)
    if corr_theta !== nothing
        recov_blocks = [(p, r) for (p, r) in fit.blocks if p === :recov || startswith(String(p), "recov_")]
        for (idx_b, b) in enumerate(corr_theta.blocks)
            String(b.group) == grp && size(b.covariance) == (2, 2) || continue
            idx_b <= length(recov_blocks) || continue
            p_blk, r_blk = recov_blocks[idx_b]
            length(r_blk) == 1 || continue
            pr = try
                profile_result(fit; level = conf_level, parm = p_blk)
            catch
                return (true, nothing)
            end
            if length(pr.ci) == 1 && isfinite(pr.ci[1].lower) && isfinite(pr.ci[1].upper)
                lo = _q34_corr_chol([pr.ci[1].lower], 2)[2, 1]
                hi = _q34_corr_chol([pr.ci[1].upper], 2)[2, 1]
                return (true, (low = min(lo, hi), high = max(lo, hi)))
            end
            return (true, nothing)
        end
        return (false, nothing)
    end

    # Case 2: 3-parameter `:recov` block (log-Cholesky triple or sd/corr)
    r_recov = nothing
    is_sd_corr = false
    for (p, r) in fit.blocks
        p === :recov || continue
        _recov_scalar_logsd(fit, r) === nothing || continue
        if _recov_is_sd_corr(fit)
            g_nm, _, sds, _ = _recov_sd_corr_decode(fit, r)
            if String(g_nm) == grp && length(sds) == 2
                r_recov = r
                is_sd_corr = true
                break
            end
        elseif length(r) == 3
            nm = first(cn[2] for cn in fit.coefnames if cn[1] === :recov)[1]
            if String(split(nm, ":")[1]) == grp
                r_recov = r
                break
            end
        end
    end
    r_recov === nothing && return (false, nothing)

    if is_sd_corr
        nms = first(cn[2] for cn in fit.coefnames if cn[1] === :recov)
        pr = try
            profile_result(fit; level = conf_level, parm = (:recov => nms[3]))
        catch
            return (true, nothing)
        end
        if length(pr.ci) == 1 && isfinite(pr.ci[1].lower) && isfinite(pr.ci[1].upper)
            lo = _binomial_partial_correlation_cholesky([pr.ci[1].lower], 2)[2, 1]
            hi = _binomial_partial_correlation_cholesky([pr.ci[1].upper], 2)[2, 1]
            return (true, (low = min(lo, hi), high = max(lo, hi)))
        end
        return (true, nothing)
    end

    θ̂ = Float64.(fit.theta)
    nθ = length(θ̂)
    nll_fn = fit.nll
    nll_hat = Float64(nll_fn(θ̂))
    isfinite(nll_hat) || return (true, nothing)
    half = Distributions.quantile(Distributions.Chisq(1), conf_level) / 2.0

    a0, b0, c0 = θ̂[r_recov[1]], θ̂[r_recov[2]], θ̂[r_recov[3]]
    sd1_0 = exp(a0)
    sd2_0 = sqrt(c0 * c0 + exp(2.0 * b0))
    (isfinite(sd1_0) && isfinite(sd2_0) && sd1_0 > 0 && sd2_0 > 0) || return (true, nothing)
    rho_hat = clamp(c0 / sd2_0, -_CORPAIRS_LINK_GUARD + 1e-12, _CORPAIRS_LINK_GUARD - 1e-12)
    eta_hat = _corpairs_guarded_link(rho_hat)

    other = Int[k for k in 1:nθ if !(k in r_recov)]
    m_other = length(other)
    psi_hat = Vector{Float64}(undef, m_other + 2)
    @inbounds for (j, idx) in enumerate(other)
        psi_hat[j] = θ̂[idx]
    end
    psi_hat[m_other + 1] = log(sd1_0)
    psi_hat[m_other + 2] = log(sd2_0)

    r1, r2, r3 = r_recov[1], r_recov[2], r_recov[3]
    function build_theta(psi::AbstractVector{T}, rho::Float64) where {T}
        th = Vector{T}(undef, nθ)
        @inbounds for (j, idx) in enumerate(other)
            th[idx] = psi[j]
        end
        lsd1 = psi[m_other + 1]
        lsd2 = psi[m_other + 2]
        th[r1] = lsd1
        th[r2] = lsd2 + 0.5 * log(1.0 - rho * rho)
        th[r3] = exp(lsd2) * rho
        return th
    end

    # Check once whether `nll_fn` accepts ForwardDiff duals.
    use_forward = try
        ForwardDiff.gradient(p -> nll_fn(build_theta(p, rho_hat)), psi_hat)
        true
    catch
        false
    end

    opts = Optim.Options(g_tol = 1e-9, f_reltol = 1e-12, iterations = 250)
    function prof_nll(eta::Float64, psi_start::Vector{Float64})
        rho = _CORPAIRS_LINK_GUARD * tanh(eta)
        obj(p) = (v = nll_fn(build_theta(p, rho)); isfinite(v) ? v : oftype(v, 1e30))
        ad = use_forward ? :forward : :finite
        res = try
            Optim.optimize(obj, psi_start, Optim.BFGS(), opts; autodiff = ad)
        catch
            return (NaN, psi_start)
        end
        pbest = Optim.minimizer(res)
        val = Float64(nll_fn(build_theta(pbest, rho)))
        return (val, pbest)
    end

    function solve_arm(dir::Float64)
        psi_cur = copy(psi_hat)
        eta_lo = eta_hat
        g_lo = -half
        step = 0.25
        eta_lim = 8.0
        for _ in 1:40
            eta_try = clamp(eta_lo + dir * step, -eta_lim, eta_lim)
            val, psi_new = prof_nll(eta_try, psi_cur)
            isfinite(val) || return NaN
            g_try = val - nll_hat - half
            if g_try >= 0.0
                psi_ref = copy(psi_cur)
                eta_star = _corpairs_bisect_root(eta_lo, eta_try, g_lo, g_try) do e
                    v, p = prof_nll(e, psi_ref)
                    isfinite(v) && (psi_ref = p)
                    return v - nll_hat - half
                end
                return isfinite(eta_star) ? _CORPAIRS_LINK_GUARD * tanh(eta_star) : NaN
            end
            eta_lo = eta_try
            g_lo = g_try
            psi_cur = psi_new
            abs(eta_lo) >= eta_lim - 1e-12 && return NaN
            step = min(step * 1.5, 1.5)
        end
        return NaN
    end

    lo_rho = solve_arm(-1.0)
    hi_rho = solve_arm(+1.0)
    (isfinite(lo_rho) && isfinite(hi_rho) && lo_rho < hi_rho) || return (true, nothing)
    return (true, (low = lo_rho, high = hi_rho))
end

function _corpairs_attach_profile_ci(fit::DrmFit, tbl, conf_level::Float64)
    n = length(tbl.estimate)
    conf_status = copy(tbl[Symbol("conf.status")])
    interval_source = copy(tbl.interval_source)
    profile_target = Vector{Union{Missing,String}}(undef, n)
    conf_low = Vector{Float64}(undef, n)
    conf_high = Vector{Float64}(undef, n)
    conf_level_col = fill(conf_level, n)
    conf_method = Vector{Union{Missing,String}}(undef, n)

    for i in 1:n
        lvl = tbl.level[i]
        if lvl == "residual"
            if tbl.modelled[i]
                conf_status[i] = "derived_interval_unavailable"
                interval_source[i] = "not_available"
                profile_target[i] = missing
                conf_low[i] = NaN
                conf_high[i] = NaN
                conf_method[i] = missing
            else
                rho_len = 0
                for (pp, r) in fit.blocks
                    pp === :rho12 && (rho_len = length(r))
                end
                pr = if fit.nll !== nothing && rho_len == 1
                    try
                        profile_result(fit; level = conf_level, parm = :rho12)
                    catch
                        nothing
                    end
                else
                    nothing
                end
                if pr !== nothing && length(pr.ci) == 1 &&
                   isfinite(pr.ci[1].lower) && isfinite(pr.ci[1].upper)
                    conf_status[i] = "profile"
                    interval_source[i] = "profile"
                    profile_target[i] = "rho12"
                    conf_low[i] = _CORPAIRS_LINK_GUARD * tanh(pr.ci[1].lower)
                    conf_high[i] = _CORPAIRS_LINK_GUARD * tanh(pr.ci[1].upper)
                    conf_method[i] = "profile"
                else
                    conf_status[i] = "profile_unavailable"
                    interval_source[i] = "not_available"
                    profile_target[i] = "rho12"
                    conf_low[i] = NaN
                    conf_high[i] = NaN
                    conf_method[i] = missing
                end
            end
        elseif lvl == "group" && tbl.from_dpar[i] == "mu" && tbl.to_dpar[i] == "mu" && !ismissing(tbl.group[i])
            supported, res = _corpairs_profile_group_cor(fit, tbl.group[i], conf_level)
            tgt = "cor:mu:$(tbl.parameter[i])"
            if res !== nothing
                conf_status[i] = "profile"
                interval_source[i] = "profile"
                profile_target[i] = tgt
                conf_low[i] = res.low
                conf_high[i] = res.high
                conf_method[i] = "profile"
            elseif supported
                conf_status[i] = "profile_unavailable"
                interval_source[i] = "not_available"
                profile_target[i] = tgt
                conf_low[i] = NaN
                conf_high[i] = NaN
                conf_method[i] = missing
            else
                conf_status[i] = "derived_interval_unavailable"
                interval_source[i] = "not_available"
                profile_target[i] = missing
                conf_low[i] = NaN
                conf_high[i] = NaN
                conf_method[i] = missing
            end
        else
            conf_status[i] = "derived_interval_unavailable"
            interval_source[i] = "not_available"
            profile_target[i] = missing
            conf_low[i] = NaN
            conf_high[i] = NaN
            conf_method[i] = missing
        end
    end

    base_vals = Tuple(
        c === Symbol("conf.status") ? conf_status :
        c === :interval_source ? interval_source :
        getfield(tbl, c)
        for c in _CORPAIRS_TABLE_COLS
    )
    return NamedTuple{_CORPAIRS_CI_TABLE_COLS}((
        base_vals...,
        profile_target, conf_low, conf_high, conf_level_col, conf_method,
    ))
end

# Guarded Fisher-z link matching drmTMB's `guarded_correlation_link(x, guard = 0.999999)`.
const _CORPAIRS_LINK_GUARD = 0.999999
_corpairs_guarded_link(x::Real) = atanh(clamp(Float64(x) / _CORPAIRS_LINK_GUARD, -1.0 + 1e-12, 1.0 - 1e-12))

function _corpairs_flatten_plus(term)
    if term isa Tuple
        return reduce(vcat, (_corpairs_flatten_plus(t) for t in term); init = Any[])
    elseif term isa FunctionTerm && term.f === (+)
        return reduce(vcat, (_corpairs_flatten_plus(a) for a in term.args); init = Any[])
    end
    return Any[term]
end

function _corpairs_re_lhs_coefs(lhs_term)
    parts = _corpairs_flatten_plus(lhs_term)
    has_zero = any(t -> t isa ConstantTerm && t.n == 0, parts)
    has_one = any(t -> t isa ConstantTerm && t.n == 1, parts)
    coefs = String[]
    if has_one || !has_zero
        push!(coefs, "(Intercept)")
    end
    for t in parts
        t isa ConstantTerm && continue
        if t isa Term
            push!(coefs, String(t.sym))
        else
            push!(coefs, string(t))
        end
    end
    return coefs
end

# Extract `(block, from_coef, to_coef)` for a correlated group random-effect block on `:mu`
# from `fit.formula`, matching drmTMB's `corpairs()` metadata.
function _corpairs_mu_group_meta(fit::DrmFit, group::AbstractString)
    f = fit.formula
    if f isa DrmFormula
        for (dpar, rhs) in f.forms
            dpar === :mu || continue
            terms = rhs isa Tuple ? collect(rhs) : Any[rhs]
            for t in terms
                t isa FunctionTerm && t.f === (|) && length(t.args) == 2 || continue
                t.args[2] isa Term && String(t.args[2].sym) == group || continue
                lhs_t = t.args[1]
                blk::Union{Missing,String} = missing
                if lhs_t isa FunctionTerm && lhs_t.f === (|) && length(lhs_t.args) == 2 &&
                   lhs_t.args[2] isa Term
                    blk = String(lhs_t.args[2].sym)
                    lhs_t = lhs_t.args[1]
                end
                coefs = _corpairs_re_lhs_coefs(lhs_t)
                if length(coefs) == 2
                    return (block = blk, from_coef = coefs[1], to_coef = coefs[2])
                end
            end
        end
    end
    return (block = missing, from_coef = missing, to_coef = missing)
end

function _corpairs_random_class(from_dpar::AbstractString, from_coef, to_coef, to_dpar::AbstractString)
    from_fam = replace(from_dpar, r"[0-9]+$" => "")
    to_fam = replace(to_dpar, r"[0-9]+$" => "")
    from_int = !ismissing(from_coef) && from_coef == "(Intercept)"
    to_int = !ismissing(to_coef) && to_coef == "(Intercept)"
    if from_fam == "mu" && to_fam == "mu"
        from_int && to_int && return "mean-mean"
        !from_int && !to_int && return "slope-slope"
        return "mean-slope"
    elseif from_fam == "sigma" && to_fam == "sigma"
        from_dpar != to_dpar && return "scale-scale"
        from_int && to_int && return "scale-scale"
        !from_int && !to_int && return "malleability"
        return "scale-slope"
    elseif (from_fam == "mu" && to_fam == "sigma") || (from_fam == "sigma" && to_fam == "mu")
        from_int && to_int && return "mean-scale"
        from_fam == "mu" && !from_int && to_int && return "slope-scale"
        from_fam == "sigma" && from_int && !to_int && return "slope-scale"
        return "mean-scale-slope"
    end
    return "$(from_dpar)-$(to_dpar)"
end

# Ordered `(group, cor)` entries for the 2x2 correlated group blocks on univariate Gaussian fits.
# It reads the same fitted group covariance as `vc` (so the two agree) and only for the 2x2
# correlated blocks the Gaussian route stores: the `(1 + x | g)` log-Cholesky `:recov` triple, the
# `sdtarget_*` + `:recov` layout of a block beside other random terms, and the SD /
# partial-correlation `:recov` layout. Anything else (other families, bivariate fits, SD
# regression, scalar or structured components, q > 2 blocks) is left out.
function _group_slope_correlation_entries(fit::DrmFit)
    entries = NamedTuple{(:group, :cor),Tuple{String,Float64}}[]
    fit.family isa Gaussian || return entries
    (_is_biv_ordinary_re_fit(fit) || _is_biv_sigma_re_fit(fit)) && return entries
    _split_logsd_decode(fit) === nothing || return entries
    cov2cor(Σ) = Σ[1, 2] / sqrt(Σ[1, 1] * Σ[2, 2])
    corr_theta = _corr_theta_decode(fit)
    if corr_theta !== nothing
        for b in corr_theta.blocks
            size(b.covariance) == (2, 2) &&
                push!(entries, (group = String(b.group), cor = cov2cor(b.covariance)))
        end
        return entries
    end
    _has_sd_regression_block(fit) && return entries
    for (p, r) in fit.blocks
        p === :recov || continue
        _recov_scalar_logsd(fit, r) === nothing || continue
        if _recov_is_sd_corr(fit)
            grp, _, sds, Σ = _recov_sd_corr_decode(fit, r)
            length(sds) == 2 && push!(entries, (group = String(grp), cor = cov2cor(Σ)))
        elseif length(r) == 3
            a, b, cc = fit.theta[r]               # log L11, log L22, L21 (as in `vc`)
            l11 = exp(a); l22 = exp(b)
            Σ = [l11^2 cc*l11; cc*l11 cc^2+l22^2]
            nm = first(cn[2] for cn in fit.coefnames if cn[1] === :recov)[1]   # "g:L11"
            push!(entries, (group = String(split(nm, ":")[1]), cor = cov2cor(Σ)))
        end
    end
    return entries
end

function _corpairs_table(fit::DrmFit)
    level = String[]
    group = Union{Missing,String}[]
    block = Union{Missing,String}[]
    from_dpar = String[]
    to_dpar = String[]
    from_coef = Union{Missing,String}[]
    to_coef = Union{Missing,String}[]
    from_response = Union{Missing,String}[]
    to_response = Union{Missing,String}[]
    class = String[]
    parameter = String[]
    estimate = Float64[]
    min_col = Float64[]
    max_col = Float64[]
    n_values = Int[]
    link_estimate = Float64[]
    link_min = Float64[]
    link_max = Float64[]
    modelled = Bool[]
    constant = Bool[]
    conf_status = String[]
    interval_source = String[]

    function push_row!(; lvl, grp, blk, fd, td, fc, tc, fr, tr, cls, parm,
                         est, mn, mx, nv, lest, lmin, lmax, mod)
        push!(level, lvl)
        push!(group, grp)
        push!(block, blk)
        push!(from_dpar, fd)
        push!(to_dpar, td)
        push!(from_coef, fc)
        push!(to_coef, tc)
        push!(from_response, fr)
        push!(to_response, tr)
        push!(class, cls)
        push!(parameter, parm)
        push!(estimate, est)
        push!(min_col, mn)
        push!(max_col, mx)
        push!(n_values, nv)
        push!(link_estimate, lest)
        push!(link_min, lmin)
        push!(link_max, lmax)
        push!(modelled, mod)
        push!(constant, isfinite(mn) && isfinite(mx) && (mx - mn) <= CORPAIRS_CONSTANT_TOL)
        push!(conf_status, "not_requested")
        push!(interval_source, "not_available")
    end

    if haskey(fit.scales, :rho12) && !isempty(fit.scales[:rho12])
        ρ = fit.scales[:rho12]
        η = _rho12_eta(fit)
        ncoef = 0
        for (pp, r) in fit.blocks
            pp === :rho12 && (ncoef = length(r))
        end
        fr, tr = if fit.formula isa BivariateDrmFormula
            String(fit.formula.response1), String(fit.formula.response2)
        else
            "y1", "y2"
        end
        push_row!(
            lvl = "residual", grp = missing, blk = missing,
            fd = "residual", td = "residual",
            fc = missing, tc = missing,
            fr = fr, tr = tr,
            cls = "residual", parm = "rho12",
            est = mean(ρ), mn = minimum(ρ), mx = maximum(ρ), nv = length(ρ),
            lest = mean(η), lmin = minimum(η), lmax = maximum(η),
            mod = ncoef > 1,
        )
    else
        resp = fit.formula isa DrmFormula ? String(fit.formula.response) : missing
        for e in _group_slope_correlation_entries(fit)
            meta = _corpairs_mu_group_meta(fit, e.group)
            fc, tc, blk = meta.from_coef, meta.to_coef, meta.block
            parm = if ismissing(fc) || ismissing(tc)
                ismissing(blk) ? "cor((Intercept),slope | $(e.group))" :
                    "cor((Intercept),slope | $(blk) | $(e.group))"
            elseif ismissing(blk)
                "cor($(fc),$(tc) | $(e.group))"
            else
                "cor($(fc),$(tc) | $(blk) | $(e.group))"
            end
            cls = ismissing(fc) || ismissing(tc) ? "mean-slope" :
                _corpairs_random_class("mu", fc, tc, "mu")
            lval = _corpairs_guarded_link(e.cor)
            push_row!(
                lvl = "group", grp = e.group, blk = blk,
                fd = "mu", td = "mu",
                fc = fc, tc = tc,
                fr = resp, tr = resp,
                cls = cls, parm = parm,
                est = e.cor, mn = e.cor, mx = e.cor, nv = 1,
                lest = lval, lmin = lval, lmax = lval,
                mod = false,
            )
        end
    end

    return NamedTuple{_CORPAIRS_TABLE_COLS}((
        level, group, block, from_dpar, to_dpar,
        from_coef, to_coef, from_response, to_response,
        class, parameter,
        estimate, min_col, max_col, n_values,
        link_estimate, link_min, link_max,
        modelled, constant,
        conf_status, interval_source,
    ))
end

"""
    predict(fit, newdata; type = :response, se = false) -> Vector / Dict / NamedTuple

Population-level prediction on `newdata` (a NamedTuple / column table) with every
random and structured effect **set to zero**: the prediction for an average group
(`b = 0`), not an average over groups. `type = :link` returns `Xβ̂`;
`type = :response` (default) returns `invlink(Xβ̂)` of the location parameter with
those random effects set to 0 (equivalently `g⁻¹(Xβ̂)`: `exp` for Poisson/Gamma,
`logistic` for Beta/Binomial/ZeroOneBeta, identity for Gaussian), as drmTMB's
`predict(type = "response")` does: "the response scale of the requested
distributional parameter", not always `E[Y]`. So for zero-inflated and hurdle
count families and zero-truncated counts it is the component count mean `μ`, for
ZeroOneBeta the Beta-component mean `logistic(Xβ̂)`, for CumulativeLogit the
location linear predictor `Xβ̂`, and for `LogNormal` the **log-scale** `μ`
(equal to `type = :link`, as in drmTMB; it was `exp(μ)` before the drmTMB
convention was adopted).

`type = :mean` returns the response mean `E[Y]` at `newdata` (drmTMB's
`predict(type = "mean")`, and what [`fitted`](@ref) returns in-sample):
`exp(μ + σ²/2)` for `LogNormal`, `(1 - π) μ` for zero-inflated counts,
`μ / (1 - P(0))` for zero-truncated counts, `(1 - π) μ / (1 - P(0))` for hurdle
counts, the zero/one-inflated mixture mean for ZeroOneBeta, the expected category
score for `CumulativeLogit` (the same quantity as [`fitted`](@ref) in-sample),
and `μ` for every other family whose mean is `μ`. It takes no `se` and is
univariate only. `type = :median` is `exp(Xβ̂)` for `LogNormal`
(the response-scale median that `type = :response` returned before), one vector
per response for a bivariate fit. A bivariate `LogNormal` fit follows the same
rule: `type = :response` is the log-scale `μ`, as in drmTMB.
A `newdata` of single values, `(; x = 0.5)`, is one row. When other columns are vectors,
a predictor given as a single value is an `ArgumentError`, and any other single value is
ignored, except that a grouping label is checked as described next. An empty `newdata`,
or formula columns of different lengths, is an `ArgumentError`.
A grouping column in `newdata` (the labels `g` of `(1 | g)`, `phylo(1 | g)` and the other
random or structured terms) does not change the prediction: a fitted group gets the same
value as no group. A missing label, or a level that was not fitted, is an `ArgumentError`,
as in drmTMB; a level is fitted when it is on a row the fit used, so a tree tip or a row of
an `animal()` or `relmat()` matrix without data is not. Labels are compared by their text, so
`"3"` is the integer group `3`. Leave the column out to predict for a new group. Only the grouping columns of the
predicted parameter are checked. A column that is also a predictor, such as a numeric `year`
in `y ~ year + (1 | year)`, may hold new values. Univariate returns a vector; bivariate
returns `Dict(:mu1 => …, :mu2 => …)`. In-sample, `predict(fit, data) ≈ fitted(fit; re = :zero)`
on the fixed-effect and ordinary `(1 | g)` routes of the GLM-type families
(Gaussian, Poisson, NegBinomial2, Gamma, Beta, Binomial); for the other families
`predict(fit, data; type = :mean) ≈ fitted(fit; re = :zero)` ([`fitted`](@ref) lists the
fits whose stored values differ).

With an identity link (Gaussian) the `b = 0` prediction is also the marginal mean,
averaged over the random-effect distribution. With a nonlinear link it is not,
because the inverse link of the average linear predictor differs from the average
of the inverse link. For a log link (Poisson, NegBinomial2, Gamma) and one normal
random intercept of SD `σ_b`, the marginal mean is `exp(Xβ̂ + σ_b²/2)`, that is
`predict(fit, newdata) .* exp(re_sd(fit)[:g]^2 / 2)` for grouping `g`. For a logit
link it has no closed form and lies between `predict` and 1/2 (strictly closer to
1/2 whenever `Xβ̂ ≠ 0`). DRModels.jl has no marginal-mean predictor: in other cases,
average `g⁻¹(Xβ̂ + b)` over `b ~ N(0, σ_b²)` numerically.

drmTMB's `predict()` with `newdata` also sets the random effects to zero, so for the
GLM-type families above the two packages' predictions compare like with like
(drmTMB's LogNormal prediction is the log-scale `μ`, which `type = :response` and
`type = :link` both return). Without `newdata`, drmTMB's `predict()`, and so its `fitted()`, add
the fitted random-effect modes for the fitted rows, and so does `predict(fit)` here.

Fixed-effect factor columns in `newdata` are coded with the levels and contrasts
of the fitted data (`drm` records them), so `newdata` may hold any subset of the
fitted levels, in any order, even one row. A fixed-effect level that was not
fitted is an `ArgumentError` naming the column, the level and the fitted levels,
as in drmTMB.

`se = false` (default) is the point prediction above. `se = true` adds
**delta-method standard errors** for the mean (the glmmTMB `se.fit` convention;
drmTMB's `predict()` has no `se.fit` argument):

- univariate → a `NamedTuple` `(; prediction, se)`;
- bivariate  → a `NamedTuple` `(; prediction::Dict, se::Dict)` keyed `:mu1, :mu2`.

The SE uses the μ-block of `vcov(fit)`: link scale `se_i = sqrt(xᵢ' Vμ xᵢ)`
(with `Vμ = vcov(fit)[r, r]`, `r` the `:mu` coef range from `fit.blocks`);
response scale multiplies by the inverse-link derivative `|dμ/dη|` at `η̂`
(identity → 1, exp → `exp(η)`, logistic → `μ(1−μ)`). It carries the uncertainty
in `β̂` only; the random-effect variance is not added. In a row where the reported mean is capped
(see [`predict_parameters`](@ref)) the response-scale SE is `NaN`, with a warning.
"""
function predict(fit::DrmFit, newdata; type::Symbol = :response, se::Bool = false)
    _check_newdata_groups(fit, newdata, _predicted_dpars(fit, type); context = "predict")
    return _predict_zero_re(fit, newdata; type, se)
end

# Row count of a table prepared by `_predict_prepare_newdata`: its columns have one length.
_predict_table_nrows(nd::NamedTuple) = isempty(nd) ? 0 : length(first(nd))

# Normalize a table or key-value mapping into a NamedTuple of columns (Refs #2074).
# `NamedTuple` passes through unchanged so scalar-row `(; x = 0.5)` and mixed
# scalar-metadata tables (for which `Tables.istable` is false) keep their exact shape.
# Any other `Tables.jl` source (such as `DataFrame` or a row table) is converted via
# `Tables.columntable`; non-table mappings fall back to `NamedTuple(pairs(data))`.
_as_columntable(data::NamedTuple) = data
function _as_columntable(data)
    Tables.istable(data) && return Tables.columntable(data)
    return NamedTuple(pairs(data))
end

# Table normalization for marginal simulators (Refs #2074): convert any `Tables.jl`
# source into a `NamedTuple` so downstream `hasproperty`/`getproperty` and `predict`
# calls see column vectors, while leaving non-tables untouched for existing validation.
_marginal_table_data(data::NamedTuple) = data
_marginal_table_data(::Nothing) = nothing
_marginal_table_data(data) = Tables.istable(data) ? Tables.columntable(data) : data

# Per-row columns of a prediction table. A table of scalars only, `(; x = 0.5)`, is one
# row (#1577, #1591). Beside vector columns a scalar is metadata and is dropped, as extra
# `data` fields are at `drm()` fit time (#1548), unless it is a fixed-effect predictor of
# the formula: that is refused rather than recycled. Zero rows, and formula columns of
# different lengths, are refused here, before a design is built (#1559, #1560, #1592). A
# vector the formula does not name (a group-level column on the fit table, such as
# `zgroup`) is not a prediction row, so it is dropped when its length differs; it gives the
# row count only when `newdata` holds no formula column (an intercept-only fit).
function _predict_prepare_newdata(f, data; context::AbstractString = "predict")
    nd = _as_columntable(data)
    one_row = !any(v -> v isa AbstractVector, values(nd))
    predictors = _formula_predictor_symbols(f)
    keep = Pair{Symbol,Any}[]
    for (k, v) in pairs(nd)
        if v isa AbstractVector
            push!(keep, k => v)
        elseif !(v isa Union{AbstractArray,Tuple})
            one_row && push!(keep, k => [v])
            one_row || !(k in predictors) || throw(ArgumentError(
                "$context: `newdata` column `$k` is a single value but other columns are " *
                "vectors; give `$k` one value per row."))
        end
    end
    used = _formula_column_symbols(f)
    rows = [k => length(v) for (k, v) in keep if k in used]
    isempty(rows) && !isempty(keep) && (rows = [first(keep[1]) => length(last(keep[1]))])
    i = findfirst(>(0) ∘ last, rows)
    i === nothing && throw(ArgumentError(
        "$context: `newdata` has no rows; give each predictor one value per row."))
    nrows = last(rows[i])
    bad = ["`$k` has $n" for (k, n) in rows if n != nrows]
    isempty(bad) || throw(ArgumentError(
        "$context: `newdata` has $nrows row(s) but column(s) " * join(bad, ", ") *
        "; every column the formula uses must have one value per row."))
    return NamedTuple(filter(kv -> length(last(kv)) == nrows, keep))
end

# Keep a response column that is already in `newdata`, so a missing response
# still marks that row as unobserved and a NaN predictor there is dropped with
# it. A prediction table that omits the response gets a finite dummy, and every
# row is checked — `predict(newdata)` with a NaN predictor is an error.
function _predict_data(nd::NamedTuple, responses::Symbol...)
    nrows = _predict_table_nrows(nd)
    extras = Pair{Symbol,Vector{Float64}}[]
    for r in responses
        haskey(nd, r) || push!(extras, r => zeros(nrows))
    end
    isempty(extras) && return nd
    return merge(nd, NamedTuple(extras))
end

# Replace a non-numeric response column of `newdata` by a finite numeric dummy of the same
# length (the response is not used by `predict`). Numeric and absent columns are untouched.
function _predict_ignore_label_response(nd::NamedTuple, response::Symbol)
    haskey(nd, response) || return nd
    col = getproperty(nd, response)
    col isa AbstractVector || return nd
    any(x -> x isa Union{AbstractString,Symbol}, col) || return nd
    return merge(nd, NamedTuple{(response,)}((zeros(length(col)),)))
end

"""
    predict(fit; type = :response) -> Vector / Dict

Without `newdata`: the prediction for the rows used in the fit, as drmTMB's `predict(fit)`.
The random and structured effects are at their fitted modes, as in [`fitted`](@ref), not at
zero; a fit without them gives the same values as `predict(fit, data)`. For the prediction
with random effects at zero call `predict(fit, data)`.

`type` has the meaning it has with new data: `:response` is the response scale of the
location parameter, `:link` its linear predictor, `:mean` is `fitted(fit)` and `:median` is
for `LogNormal` only. Rows dropped for a missing response are not returned. The fit does not
keep its data, so an `ArgumentError` that says what to call is thrown for `se = true`, on a
route that does not keep the fitted modes, and for `type = :link` when a fitted value is so
close to the edge of its range that the linear predictor cannot be recovered from it.
"""
function predict(fit::DrmFit; type::Symbol = :response, se::Bool = false)
    type in (:response, :link, :mean, :median) || throw(ArgumentError(
        "predict: `type` must be :response, :link, :mean or :median"))
    se && throw(ArgumentError(
        "predict: standard errors need the data; call `predict(fit, data; se = true)`"))
    type === :median && !(fit.family isa LogNormal) && throw(ArgumentError(
        "predict: `type = :median` is defined for LogNormal fits only"))
    if haskey(fit.means, :mu1)
        type === :mean && throw(ArgumentError(
            "predict: `type = :mean` is defined for univariate fits; use `type = :response`"))
        # Gaussian, and LogNormal on the log scale: the stored locations are the linear predictors
        fit.family isa Union{Gaussian,LogNormal} || throw(ArgumentError(
            "predict: call `predict(fit, data)` for this bivariate fit"))
        if _fit_mean_has_random_term(fit)
            # the bivariate ordinary `(1 | p | g)` route keeps its group effects: X b + u_g, as `fitted(fit)`
            _is_biv_ordinary_re_fit(fit) ||
                throw(ArgumentError(_fitted_no_modes_message(fit, :predict)))
            cond = _biv_ordinary_re_fitted(fit)
            return Dict(k => copy(cond[k]) for k in (:mu1, :mu2))
        end
        return Dict(k => type === :median ? exp.(fit.means[k]) : copy(fit.means[k]) for k in (:mu1, :mu2))
    end
    mu = _fitted_component_mu(fit, :conditional, :predict)   # refuses a route without fitted modes
    type === :mean && return fitted(fit)
    return _predict_fitted_rows(fit, mu, type)
end

# Location parameter of the rows used in the fit, at the fitted modes, on the scale of `type`.
# `mu` is the conditional component mean from `_fitted_component_mu`.
function _predict_fitted_rows(fit::DrmFit, mu, type::Symbol)
    fam, sc = fit.family, fit.scales
    if fam isa Union{CumulativeLogit,ZeroOneBeta}
        # `means[:mu]` is E[Y] here; the location parameter is kept in `scales`
        key = fam isa CumulativeLogit ? :ordinal_eta : :beta_mu
        modes = get(sc, :cond_fit_eta_re, get(sc, :cond_eta_re, nothing))
        haskey(sc, key) && modes !== nothing &&
            (modes = _modes_per_input_row(fit, modes, length(sc[key])))
        haskey(sc, key) && (modes === nothing || length(modes) == length(sc[key])) ||
            throw(ArgumentError(_fitted_no_modes_message(fit, :predict)))
        mu = copy(sc[key])
        if fam isa CumulativeLogit
            modes === nothing || (mu .+= modes)
            return _fitted_used_rows(fit, mu)
        end
        modes === nothing || (mu = _logistic.(log.(mu ./ (1 .- mu)) .+ modes))
    end
    mu = copy(_fitted_used_rows(fit, mu))
    # a LogNormal fit stores exp(mu); its response scale is the log-scale location (drmTMB)
    (type === :median || (type === :response && !(fam isa LogNormal))) && return mu
    lk = fam isa ZeroOneBeta ? _ranef_link(fam) : fam isa TruncatedPoisson ? (log, exp) :
         fam isa SkewNormal ? (identity, identity) : _fitted_link(fam)
    lk === nothing && throw(ArgumentError(
        "predict: call `predict(fit, data; type = :link)` for this $(typeof(fam).name.name) fit"))
    lk[1] === identity && return mu
    eta = lk[1].(mu)
    # The stored value can sit on a clamp (|eta| = 30) or, near 1 on a logit scale, carry too few
    # digits to give the linear predictor back; refuse rather than return a wrong one.
    bound = fam isa LogNormal ? Inf : fam isa Union{Binomial,Beta,BetaBinomial,ZeroOneBeta} ? 20.0 : 29.0
    all(i -> abs(eta[i]) <= bound && isapprox(lk[2](eta[i]), mu[i]; rtol = 1e-8), eachindex(mu)) ||
        throw(ArgumentError("predict: the linear predictor cannot be recovered from the fitted " *
            "values of this fit (some are at the edge of their range); call " *
            "`predict(fit, data; type = :link)`"))
    return eta
end

# `predict(fit, newdata)` without the check of the grouping columns. The package calls this on
# the rows of the fit (which may hold a group whose responses are all missing).
function _predict_zero_re(fit::DrmFit, newdata; type::Symbol = :response, se::Bool = false)
    se && _is_fixed_prior_fit(fit) && fit.estim_method === :MAP && throw(ArgumentError("predict: standard errors are not qualified for $(_prior_kind_label(fit)) fits"))
    f = fit.formula
    f === nothing && error("predict: this fit did not retain its formula")
    type in (:response, :link, :mean, :median) ||
        error("predict: `type` must be :response, :link, :mean or :median")
    if type === :mean
        se && throw(ArgumentError("predict: standard errors are not available for `type = :mean`"))
        return _predict_mean(fit, newdata)
    elseif type === :median
        fit.family isa LogNormal || throw(ArgumentError(
            "predict: `type = :median` is defined for LogNormal fits only"))
        out = _predict_zero_re(fit, newdata; type = :link, se)
        if f isa BivariateDrmFormula   # one vector per response (Dict)
            se || return Dict(k => exp.(v) for (k, v) in out)
            return (; prediction = Dict(k => exp.(v) for (k, v) in out.prediction),
                      se = Dict(k => exp.(out.prediction[k]) .* out.se[k] for k in keys(out.se)))
        end
        return se ? (; prediction = exp.(out.prediction), se = exp.(out.prediction) .* out.se) :
                    exp.(out)
    end
    # drmTMB's `predict(type = "response")` for lognormal is the log-scale `mu`
    # (the "response scale" of the location parameter), i.e. the link scale.
    fit.family isa LogNormal && type === :response && (type = :link)
    nd = _predict_prepare_newdata(f, newdata)
    nrows = _predict_table_nrows(nd)
    V = se ? vcov(fit) : nothing
    if f isa DrmFormula
        # allow_phylo_slope: a fitted Gaussian `phylo(1 + x | g)` formula (#620)
        # must still yield its fixed design here; the flag only relaxes parsing.
        allow_sd_animal_slope = fit.family isa Union{Binomial,Gamma} &&
            any(item.target.level === :animal for item in _sd_target_parts(f))
        allow_sd_animal_slope |= fit.family isa Union{Poisson,NegBinomial2,Gaussian} &&
            any(item.target.level === :animal for item in _sd_target_parts(f))
        allow_sd_relmat_slope = fit.family isa Union{Binomial,Poisson,Gaussian,Gamma,NegBinomial2} &&
            any(item.target.level === :relmat for item in _sd_target_parts(f))
        allow_sd_spatial_slope = fit.family isa Union{Binomial,Gaussian,Gamma,NegBinomial2} &&
            any(item.target.level === :spatial for item in _sd_target_parts(f))
        q2_label_ok = fit.family isa Union{Gaussian,Poisson,NegBinomial2}
        allow_gamma_animal_intercept_slope = fit.family isa Union{Gamma,Gaussian,Poisson,NegBinomial2} &&
            _animal_intercept_slope(Dict(f.forms)[:mu]; allow_label = q2_label_ok) !== nothing
        allow_binomial_phylo_slope_only = fit.family isa Union{Binomial,Gamma} &&
            !isempty(_sdphylo_parts(f))
        mean_rhs = _strip_fitted_q2_terms(fit, Dict(f.forms)[:mu])
        if fit.family isa Binomial
            interaction = _binomial_phylo_interaction_parts(mean_rhs)
            interaction === nothing || (mean_rhs = interaction.fixed_rhs)
        end
        fixed_mu, _, _, _ = _split_ranef(mean_rhs; allow_phylo_slope = true,
                                         allow_animal_slope = allow_sd_animal_slope,
                                         allow_relmat_slope = allow_sd_relmat_slope,
                                         allow_relmat_intercept_slope = fit.family isa Union{Gaussian,Poisson,NegBinomial2} &&
                                             _animal_intercept_slope(Dict(f.forms)[:mu]; kind = relmat,
                                                                     allow_label = q2_label_ok) !== nothing,
                                         allow_labelled_intercept_slope = q2_label_ok,
                                         allow_spatial_slope = allow_sd_spatial_slope,
                                         allow_phylo_slope_only = allow_binomial_phylo_slope_only,
                                         allow_animal_intercept_slope =
                                             allow_gamma_animal_intercept_slope,
                                         allow_temporal = true)
        # #1006: an `offset(...)` the fitter applied (coefficient fixed at 1) is
        # stripped from the design and added to η, exactly as at fit time.
        fixed_mu, off = _predict_offset(fit, fixed_mu, nd, :mu)
        # A label response (strings/symbols) in `newdata` is never read by `predict`; the
        # CumulativeLogit fit accepted labels, so a table that still carries the label column
        # (as drmTMB's ordered factor does) must not reach the numeric response reader.
        fit.family isa CumulativeLogit && (nd = _predict_ignore_label_response(nd, f.response))
        ndr = _predict_data(nd, f.response)
        Xnew, η = _predict_design(fit, f.response, fixed_mu, ndr, :mu, f.schema_cache, off;
                                  drop_intercept = fit.family isa CumulativeLogit)
        pred = type === :link ? η : _mean_response(fit.family, η)
        se || return pred
        r = _block_range(fit, :mu)
        se_vec = _delta_se(Xnew, view(V, r, r), η, type, fit.family, :mu)
        _blank_clamped_se!(se_vec, fit, :mu, η, type, :predict)   # #1796
        return (; prediction = pred, se = se_vec)
    else  # BivariateDrmFormula
        fm = Dict(f.forms)
        fixed1, _, _, _ = _split_ranef(fm[:mu1])
        fixed2, _, _, _ = _split_ranef(fm[:mu2])
        nd1 = _predict_data(nd, f.response1)
        nd2 = _predict_data(nd, f.response2)
        # #1000: reuse the training schema so a factor-level subset of newdata
        # keeps the fitted contrasts (same cache as the univariate path).
        X1, η1 = _predict_design(fit, f.response1, fixed1, nd1, :mu1, f.schema_cache, nothing)
        X2, η2 = _predict_design(fit, f.response2, fixed2, nd2, :mu2, f.schema_cache, nothing)
        pred = type === :link ?
            Dict(:mu1 => η1, :mu2 => η2) :
            Dict(:mu1 => _mean_response(fit.family, η1),
                 :mu2 => _mean_response(fit.family, η2))
        se || return pred
        r1 = _block_range(fit, :mu1); r2 = _block_range(fit, :mu2)
        se_dict = Dict(
            :mu1 => _delta_se(X1, view(V, r1, r1), η1, type, fit.family, :mu1),
            :mu2 => _delta_se(X2, view(V, r2, r2), η2, type, fit.family, :mu2))
        _blank_clamped_se!(se_dict[:mu1], fit, :mu1, η1, type, :predict)   # #1796
        _blank_clamped_se!(se_dict[:mu2], fit, :mu2, η2, type, :predict)
        return (; prediction = pred, se = se_dict)
    end
end

# E[Y] at `newdata` (drmTMB `predict(type = "mean")`): the component parameters
# from `predict_parameters`, combined as in `fitted`. Population level.
function _predict_mean(fit::DrmFit, newdata)
    fit.formula isa DrmFormula || throw(ArgumentError(
        "predict: `type = :mean` is defined for univariate fits; use `type = :response`"))
    if fit.family isa CumulativeLogit
        # expected category score at `newdata` (drmTMB `ordinal_expected_score()`): the
        # intercept-free `Xβ̂` from `predict(type = :link)` and the fitted cutpoints.
        η = _predict_zero_re(fit, newdata; type = :link)
        δ = coef(fit, :cutpoints)
        cuts = cumsum(vcat(δ[1], exp.(δ[2:end])))
        return _cumulative_score(η, cuts, length(δ) + 1)
    end
    pp = _predict_parameters_zero_re(fit, newdata)
    if fit.family isa ZeroOneBeta
        return (1 .- pp[:zoi]) .* pp[:mu] .+ pp[:zoi] .* pp[:coi]
    end
    return _mean_from_parameters(fit.family, pp[:mu], get(pp, :sigma, nothing),
                                 get(pp, :zi, nothing), get(pp, :hu, nothing))
end

# Coefficient names of one block, or `nothing` when the fit has no such block.
function _block_coefnames(fit::DrmFit, p::Symbol)
    for (q, ns) in fit.coefnames
        q === p && return ns
    end
    return nothing
end

# Design matrix and linear predictor of parameter `p` at `newdata` (`ndr`, the
# dummy response column already merged in). The training schema is read, never
# written (`store_schema = false`). The columns built from `newdata` must be the
# fitted block's columns, in order. A missing cache still rebuilds contrasts
# from `newdata`; the column-name guard then refuses a mismatch (#1000).
function _predict_design(fit::DrmFit, resp::Symbol, rhs, ndr, p::Symbol, cache, off;
                         drop_intercept::Bool = false)
    _, X, nms = _design(resp, rhs, ndr; schema_cache = cache, schema_key = p,
                        store_schema = false)
    if drop_intercept
        ic = findfirst(==("(Intercept)"), nms)
        if ic !== nothing
            keep = setdiff(1:length(nms), ic)
            X = X[:, keep]
            nms = nms[keep]
        end
    end
    fitted = _block_coefnames(fit, p)
    if fitted !== nothing && nms != fitted
        throw(ArgumentError("predict: the `$p` design built from `newdata` has columns " *
            "[" * join(nms, ", ") * "] but the fitted coefficients are [" *
            join(fitted, ", ") * "]. A factor in `newdata` probably has a different set " *
            "or order of levels than the data the model was fitted to; supply every " *
            "fitted level (unused rows can be dropped from the result afterwards)."))
    end
    η = X * coef(fit, p)
    off === nothing || (η = η .+ off)
    return X, η
end

# Strip an `offset(...)` term from parameter `p`'s fixed RHS and evaluate it on
# `newdata` (#1006). Only an offset the fitter actually APPLIED is handled here:
# the Poisson mean strips it at fit time (`_extract_offset`, poisson.jl), so its
# fitted names carry no `offset(...)` column. A family that does not strip it
# fitted the term as an ordinary covariate with its own coefficient, so it stays
# in the design and is predicted the same way it was fitted.
function _predict_offset(fit::DrmFit, rhs, nd, p::Symbol)
    p === :mu || return rhs, nothing
    fitted = _block_coefnames(fit, p)
    (fitted === nothing || any(n -> startswith(n, "offset("), fitted)) && return rhs, nothing
    rhs2, offset_term = _extract_offset(rhs)
    offset_term === nothing && return rhs, nothing
    cols = _rhs_columns(offset_term)
    if cols !== nothing
        for c in cols
            _has_table_column(nd, c) ||
                throw(ArgumentError("predict: the offset column `$c` is missing from " *
                    "`newdata`; supply it (for example the log exposure of each new row)."))
            col = _table_column(nd, c)
            (col isa AbstractVector && any(ismissing, col)) &&
                throw(ArgumentError("predict: the offset column `$c` in `newdata` contains `missing`."))
        end
    end
    return rhs2, _offset_vector(offset_term, nd)
end

# Inverse mean-link per family: maps the linear predictor Xβ to the response
# scale (matching `fitted` except ZeroOneBeta, whose fitted value is the
# unconditional mixture mean). Identity for Gaussian/Student; exp for log-link
# families; logistic for logit-link families including ZeroOneBeta; linear
# predictor otherwise.
function _mean_response(fam, η)
    if fam isa Poisson || fam isa NegBinomial2 || fam isa TruncatedNegBinomial2 || fam isa TruncatedPoisson ||
       fam isa Gamma || fam isa LogNormal || fam isa Tweedie
        return exp.(clamp.(η, -30.0, 30.0))
    elseif fam isa Binomial
        return _binomial_mean.(Ref(fam), clamp.(η, -30.0, 30.0))
    elseif fam isa Beta || fam isa BetaBinomial || fam isa ZeroOneBeta
        return _logistic.(clamp.(η, -30.0, 30.0))
    else
        return η
    end
end

# Inverse link for one distributional parameter, mapping its linear predictor
# Xβ to the response scale exactly as the fitters store it in `fit.scales` /
# `fit.means`. The mapping lives here so `predict_parameters(:response)`
# reproduces the in-sample fitted parameters. Sources reused:
#   :mu    → `_mean_response(fam, η)` (identity/exp/logistic; gaussian_core.jl)
#   :sigma → exp.(η)                  (e.g. gaussian_core.jl `_fit_fixed_gaussian`)
#   :nu    → 2 .+ exp.(η) for Student (student.jl; ν>2), identity for SkewNormal
#            (slant α), `_logit12.(η)` for Tweedie (tweedie.jl)
#   :zi    → `_logistic.(η)`          (poisson.jl / negbinomial.jl)
#   :hu    → `_logistic.(η)`          (poisson.jl / negbinomial.jl)
#   :zoi   → `_logistic.(η)`          (zeroonebeta.jl)
#   :coi   → `_logistic.(η)`          (zeroonebeta.jl)
# Bivariate Gaussian (gaussian_bivariate.jl `drm(::BivariateDrmFormula, …)`):
#   :mu1, :mu2     → `_mean_response(fam, η)` (identity for Gaussian)
#   :sigma1, :sigma2 → exp.(η)
#   :rho12         → RHO_GUARD .* tanh.(η)  (guarded atanh link; matches fit.scales[:rho12])
function _param_response(fam, p::Symbol, η)
    if p === :mu || p === :mu1 || p === :mu2
        return _mean_response(fam, η)
    elseif p === :sigma || p === :sigma1 || p === :sigma2
        return exp.(η)
    elseif p === :rho12
        return RHO_GUARD .* tanh.(η)   # guarded link, matches the fit's stored ρ12
    elseif p === :nu
        fam isa Tweedie && return _logit12.(η)
        fam isa Student && return _student_nu_response.(η)   # ν = 2 + exp(η) > 2 (Refs #2070)
        fam isa SkewNormal && return η                       # slant α, identity
        throw(ArgumentError("predict_parameters: no inverse link known for :nu on $(typeof(fam))"))
    elseif p === :zi || p === :hu || p === :zoi || p === :coi
        return _logistic.(η)
    else
        throw(ArgumentError("predict_parameters: no inverse link known for parameter `$p`"))
    end
end

# Inverse-link derivative dμ/dη at the linear predictor η for parameter `p`,
# mirroring `_param_response` link-by-link. Used by the delta method to map a
# link-scale standard error to the response scale:
#   se_response(η) = |dμ/dη| · se_link(η).
# Derivatives (g⁻¹ is the inverse link applied in `_param_response`):
#   identity → 1;  exp → exp(η);  logistic μ=σ(η) → μ(1−μ);  tanh ρ=tanh(η) → 1−ρ²;
#   Tweedie ν via `_logit12` (1 + sigmoid → range (1,2)) → sig·(1−sig) with sig=σ(η).
function _link_deriv(fam, p::Symbol, η)
    if p === :mu || p === :mu1 || p === :mu2
        if fam isa Poisson || fam isa NegBinomial2 || fam isa TruncatedNegBinomial2 || fam isa TruncatedPoisson ||
           fam isa Gamma || fam isa LogNormal || fam isa Tweedie
            return exp.(clamp.(η, -30.0, 30.0))               # log link
        elseif fam isa Binomial && fam.link === :probit
            return Distributions.pdf.(Distributions.Normal(), clamp.(η, -30.0, 30.0))   # probit link
        elseif fam isa Binomial && fam.link === :cloglog
            ηc = clamp.(η, -30.0, 30.0)
            return exp.(ηc .- exp.(ηc))                       # cloglog link: d/dη (1 - exp(-exp η))
        elseif fam isa Beta || fam isa Binomial || fam isa BetaBinomial || fam isa ZeroOneBeta
            μ = _logistic.(clamp.(η, -30.0, 30.0))            # logit link
            return μ .* (1 .- μ)
        else
            return ones(length(η))                            # identity link
        end
    elseif p === :sigma || p === :sigma1 || p === :sigma2
        return exp.(η)                                        # log link
    elseif p === :rho12
        ρ = tanh.(η)                                          # atanh link
        return RHO_GUARD .* (1 .- ρ .^ 2)                     # guarded: dρ/dη = RHO_GUARD·sech²(η)
    elseif p === :nu
        if fam isa Tweedie
            s = _logistic.(η)                                 # _logit12 = 1 + σ(η)
            return s .* (1 .- s)
        elseif fam isa Student
            return exp.(η)                                    # d(2+exp)/dη
        elseif fam isa SkewNormal
            return ones(length(η))                            # identity
        else
            throw(ArgumentError("predict: no inverse-link derivative known for :nu on $(typeof(fam))"))
        end
    elseif p === :zi || p === :hu || p === :zoi || p === :coi
        μ = _logistic.(η)                                     # logit link
        return μ .* (1 .- μ)
    else
        throw(ArgumentError("predict: no inverse-link derivative known for parameter `$p`"))
    end
end

# The clamp in force for parameter `p` of this fit, `(lo, hi, margin)`, or `nothing` (#1796). For a
# mean that `_mean_response` caps at +-30 the band is that cap, or the narrower one the fit used.
function _clamp_band(fit::DrmFit, p::Symbol)
    if p === :sigma
        haskey(fit.scales, :clamp_sigma) || return nothing
        return Tuple(fit.scales[:clamp_sigma])
    elseif p in (:mu, :mu1, :mu2)
        haskey(fit.scales, :clamp_mu) && return Tuple(fit.scales[:clamp_mu])
        return _caps_mean(fit.family) ? (-30.0, 30.0, 0.0) : nothing
    end
    return nothing
end
_caps_mean(fam) = fam isa Union{Poisson,NegBinomial2,TruncatedNegBinomial2,TruncatedPoisson,Gamma,
                                LogNormal,Tweedie,Binomial,Beta,BetaBinomial,ZeroOneBeta}

# sigma as the NB2 / Gamma / Beta likelihood scores it: the clamped predictor, not the raw `exp(η)`
# (#1796; the fitters store the training rows that way, see `_reported_sigma`).
function _scored_sigma(fit::DrmFit, η)
    band = fit.family isa Union{NegBinomial2,TruncatedNegBinomial2,Gamma,Beta} ?
           _clamp_band(fit, :sigma) : nothing
    band === nothing && return exp.(η)
    lo, hi, margin = band
    return margin > 0 ? _reported_sigma(η, lo, hi, margin) : _reported_sigma(η, lo, hi)
end

# Where a clamp is active the reported value does not follow the linear predictor, so a Wald SE is
# not defined there: it becomes `NaN` and a warning says why (#1796, drmTMB's `clamp_limited`). A
# scale row loses its SE on both scales; a capped mean only on the response scale.
function _blank_clamped_se!(se::AbstractVector, fit::DrmFit, p::Symbol, η, type::Symbol, who::Symbol)
    band = p !== :sigma && type === :link ? nothing : _clamp_band(fit, p)
    band === nothing && return se
    lo, hi, _ = band
    hit = findall(e -> e < lo || e > hi, η)
    isempty(hit) && return se
    se[hit] .= NaN
    shown = join(first(hit, 5), ", ") * (length(hit) > 5 ? ", ..." : "")
    @warn "$who: the standard error of `$p` is NaN in $(length(hit)) of $(length(η)) rows " *
          "(row $shown). Their linear predictor is outside [$lo, $hi], where `$p` is clamped, so " *
          "a Wald standard error is not defined there (clamp_limited)."
    return se
end

# Coefficient (vcov / theta) index range for one distributional parameter block,
# read straight off `fit.blocks` (Vector{Pair{Symbol,UnitRange}}).
_block_range(fit::DrmFit, p::Symbol) = begin
    for (q, r) in fit.blocks
        q === p && return r
    end
    throw(ArgumentError("no parameter $p in fit (have $(first.(fit.blocks)))"))
end

# Delta-method standard errors for one parameter from its design rows `Xp`, the
# corresponding vcov sub-block `Vp`, and (for the response scale) the inverse-link
# derivative at η̂. Link-scale: se_i = sqrt(xᵢ' Vp xᵢ). Response-scale multiplies
# by |dμ/dη| at η̂_i. Centralised so the point value and its SE stay consistent.
function _delta_se(Xp::AbstractMatrix, Vp::AbstractMatrix, η::AbstractVector,
                   type::Symbol, fam, p::Symbol)
    se_link = isempty(_flagged_coords(Vp)) ?
        [sqrt(max(0.0, dot(view(Xp, i, :), Vp, view(Xp, i, :)))) for i in 1:size(Xp, 1)] :
        sqrt.(max.(0.0, _delta_variances(Xp, Vp)))
    type === :link && return se_link
    return abs.(_link_deriv(fam, p, η)) .* se_link
end

"""
    predict_parameters(fit; type = :response) -> Dict{Symbol,Vector{Float64}}

Without `newdata`: every distributional parameter for the rows used in the fit, as
[`predict`](@ref)`(fit)` does for the location. Random and structured effects are at their
fitted modes, not at zero; a fit without them gives the values of
`predict_parameters(fit, data)`. For the values with random effects at zero call
`predict_parameters(fit, data)`.

The scale of each parameter is the one it has with new data. So for `LogNormal` with
`type = :response`, `:mu` is `exp` of the log-scale location (the median), as in
`predict_parameters(fit, data)`, while `predict(fit)` returns the log-scale location.
Rows dropped for a missing response are not returned.

The fit does not keep its data, so an `ArgumentError` that names the parameter is thrown when
the fit does not keep it for each row (for example a `sigma` with a random effect whose modes
are not kept, or `sigma ~ x` beside `meta_V(v)`), when `type = :link` and the linear predictor
cannot be recovered from the kept value, and for `se = true`.
"""
function predict_parameters(fit::DrmFit; type::Symbol = :response, se::Bool = false)
    type in (:response, :link) || throw(ArgumentError(
        "predict_parameters: `type` must be :response or :link"))
    se && throw(ArgumentError("predict_parameters: standard errors need the data; " *
        "call `predict_parameters(fit, data; se = true)`"))
    # `predict(fit)` returns the log-scale location of a LogNormal fit; `:median` is `exp` of it
    loc = predict(fit; type = type === :response && fit.family isa LogNormal ? :median : type)
    out = loc isa AbstractDict ? Dict{Symbol,Vector{Float64}}(loc) :
          Dict{Symbol,Vector{Float64}}(:mu => loc)
    n = length(first(values(out)))
    for (p, _) in fit.blocks
        (p in _UNIVARIATE_DPARS || p in _BIVARIATE_DPARS || p === :sd || p === :sd_phylo ||
         startswith(String(p), "sdtarget_")) && !haskey(out, p) || continue
        val = _fitted_row_parameter(fit, p, n)
        val === nothing && throw(ArgumentError(
            "predict_parameters: this fit does not keep `$(_sd_block_label(fit, p))` for each fitted row; call " *
            "`predict_parameters(fit, data)` for the values with random effects at zero."))
        out[p] = type === :link ? _fitted_row_parameter_link(fit, p, val) : val
    end
    return out
end

# Response-scale value of parameter `p` for the `n` rows used in the fit, or `nothing` when the
# fit does not keep it for each row (or keeps another quantity under that name).
function _fitted_row_parameter(fit::DrmFit, p::Symbol, n::Int)
    sc = fit.scales
    forms = fit.formula === nothing ? Dict{Symbol,Any}() : Dict(fit.formula.forms)
    key = p
    if !(p === :sd || p === :sd_phylo || startswith(String(p), "sdtarget_")) &&
       haskey(forms, p) && _rhs_has_random_term(forms[p])
        # Most routes keep `sigma` with its random effect at zero. The conditional value is in
        # `:cond_fit_sigma`, or in `:sigma` itself when the zero-effect value is kept next to it.
        p === :sigma || return nothing
        fixed = get(sc, :sigma_fixed, get(sc, :sigma_population, nothing))
        if haskey(sc, :cond_fit_sigma)
            key = :cond_fit_sigma
        elseif fixed === nothing || length(fixed) != length(get(sc, :sigma, Float64[]))
            return nothing
        end
    elseif p === :sigma && any(_rhs_has_meta_V, values(forms))
        # `scales[:sigma]` is sqrt(v + sigma^2) here; only a constant sigma can be given back
        _block_coefnames(fit, p) == ["(Intercept)"] || return nothing
        return fill(exp(only(coef(fit, p))), n)
    end
    haskey(sc, key) || return nothing
    val = _fitted_used_rows(fit, sc[key])
    return length(val) == n && all(isfinite, val) ? collect(Float64, val) : nothing
end

_rhs_has_meta_V(rhs) = any(t -> t isa FunctionTerm && t.f === meta_V, rhs isa Tuple ? rhs : (rhs,))

# Linear predictor of a kept parameter value. The likelihoods clamp some linear predictors, so a
# value at (or beyond) the narrowest clamp in use, or one that carries too few digits, is refused.
function _fitted_row_parameter_link(fit::DrmFit, p::Symbol, val::Vector{Float64})
    fam = fit.family
    is_sd = p === :sd || p === :sd_phylo || startswith(String(p), "sdtarget_")
    p === :nu && fam isa SkewNormal && return val
    if p === :nu && fam isa Student && haskey(fit.scales, :eta_nu)
        eta = _fitted_used_rows(fit, fit.scales[:eta_nu])
        if length(eta) == length(val) &&
           all(i -> isfinite(eta[i]) && _student_nu_response(eta[i]) === val[i], eachindex(val))
            return collect(Float64, eta)
        end
    end
    logit(v) = log(v) - log1p(-v)
    link = is_sd || p in (:sigma, :sigma1, :sigma2) ? log :
           p === :rho12 ? v -> atanh(v / _rho12_guard(fit)) :
           p === :nu ? (fam isa Tweedie ? v -> logit(v - 1) : v -> log(v - 2)) : logit
    refuse() = throw(ArgumentError(
        "predict_parameters: the linear predictor of `$p` cannot be recovered from the kept values " *
        "of this fit (some are at the edge of their range); call `predict_parameters(fit, data; type = :link)`"))
    eta = try
        link.(val)
    catch err
        err isa DomainError || rethrow()
        refuse()
    end
    bound = is_sd ? (fam isa Binomial ? 12.0 : 29.9) : p === :nu && fam isa Tweedie ? 11.999 :
            p === :sigma && !(fam isa Union{Gaussian,LogNormal,Student,SkewNormal}) ? 14.999 : 29.9
    slope = is_sd ? val : _link_deriv(fam, p, eta)
    all(i -> abs(eta[i]) < bound && eps(val[i]) <= 1e-8 * abs(slope[i]), eachindex(val)) || refuse()
    return eta
end

"""
    predict_parameters(fit, newdata; type = :response, se = false)
        -> Dict{Symbol,Vector{Float64}}  (se = false)
        -> Dict{Symbol,NamedTuple}        (se = true)

Population-level prediction of **every** distributional parameter at `newdata`
(a NamedTuple / column table), with random / structured effects set to zero
(exactly like [`predict`](@ref): the average group, not an average over groups).
A missing or unfitted level in the grouping column of any parameter, or of an
`sd(group) ~ …` formula, is refused, as in `predict`. The returned `Dict` has one entry per
distributional parameter the model carries — always `:mu` and (when the family
uses it) `:sigma`, plus any family extras present (`:nu`, `:zi`, `:hu`, `:zoi`,
`:coi`; a ZeroOneBeta fit always returns `:zoi` and `:coi`, intercept-only when no
formula was written for them). For supported Binomial, BetaBinomial, Poisson, NB2, zero-truncated NB2, Gamma, Beta,
Student, or Tweedie random-effect SD fits with `sd(group) ~ …`, it also contains
`:sd`: the random-effect SD evaluated for
each row's group, repeated for rows in the same group. If `newdata` leaves the grouping
column out, each row is its own group.

`type = :response` (default) applies each parameter's inverse link. For `LogNormal`, `:mu` is
`exp(mu)` (the median), not the log-scale `mu` that [`predict`](@ref) returns. Student
`nu` returns the full degrees of freedom `2 + exp(η)`, floored at `nextfloat(2.0)`
for finite `η` when `2 + exp(η)` would round to `2.0` in `Float64`; SkewNormal `nu` returns
the slant on its identity link; Tweedie `nu` returns `1 + logistic(η)`.
ZeroOneBeta `mu` uses the logistic link and returns the interior beta-component
mean, rather than the zero/one-inflated mixture mean. Do not assume in-sample
equality with [`marginal_parameters`](@ref) or [`fitted`](@ref): stored values
can include conditional random effects, a mixture mean, or another scale.
This includes LogNormal routes delegated to Gaussian fits that store
conditional means, and a `meta_V` `sigma` stored as `√(v + σ²)`.
`type = :link` returns the linear predictor `Xβ̂` per parameter (the working
scale).

For a univariate fit the parameters are `:mu`, (`:sigma`) plus family extras; for
a bivariate fit they are `:mu1, :mu2, :sigma1, :sigma2, :rho12` (each from its own
fixed-effects RHS, with the σ links `exp` and the ρ12 link `tanh`).

`se = false` (default) returns `Dict{Symbol,Vector{Float64}}` of point values.
`se = true` returns `Dict{Symbol,NamedTuple}` with `p => (; value, se)` per
parameter: each `se` is the **delta-method** standard error using that parameter's
own coef range `r_p` from `fit.blocks` (`V_p = vcov(fit)[r_p, r_p]`), the response
scale multiplying by that parameter's inverse-link derivative at `η̂` (`:sigma`→`exp`,
`:rho12`→`1−ρ²`, etc.). `value` matches the `se = false` point prediction.

**Clamped rows.** Some likelihoods clamp a linear predictor to a fixed band (for example log
`sigma` to ±20 for NegBinomial2 and ±15 for Gamma and Beta; the sparse Laplace routes to ±4; the
Gaussian core has no clamp). A row whose `sigma` predictor is outside the band that this fit used
gets `se = NaN` on both scales, with a warning, because no Wald standard error is defined there.
For NegBinomial2, TruncatedNegBinomial2, Gamma and Beta its response-scale `value` is the clamped
`sigma` that the likelihood used, not `exp(Xβ̂)`. A mean is reported as `exp` or `logistic` of a predictor capped
at ±30 (NegBinomial2 quadrature and fixed-effect fits use ±20 in the likelihood); past the cap the
response-scale `se` is `NaN` and the link-scale `se` is unchanged. drmTMB does the same for
`sigma` (`conf.status = "clamp_limited"`) with its own band, ±12 by default.

# Example
```julia
x = randn(200)
y = 0.5 .- 0.8 .* x .+ exp.(-0.3 .+ 0.4 .* x) .* randn(200)
data = (; y, x)
fit = drm(bf(@formula(y ~ 1 + x), @formula(sigma ~ 1 + x)), Gaussian(); data)

p = predict_parameters(fit, data)              # Dict(:mu => …, :sigma => …)
p[:mu]    ≈ fit.means[:mu]                      # in-sample reproduction
p[:sigma] ≈ fit.scales[:sigma]

predict_parameters(fit, data; type = :link)[:mu]   # == Xβ̂ (predict link scale)
```
"""
function predict_parameters(fit::DrmFit, newdata; type::Symbol = :response,
                            se::Bool = false)
    _check_newdata_groups(fit, newdata; context = "predict_parameters")
    return _predict_parameters_zero_re(fit, newdata; type, se)
end

# `predict_parameters(fit, newdata)` without the check of the grouping columns, as `_predict_zero_re`.
function _predict_parameters_zero_re(fit::DrmFit, newdata; type::Symbol = :response,
                                     se::Bool = false)
    se && _is_fixed_prior_fit(fit) && fit.estim_method === :MAP && throw(ArgumentError("predict_parameters: standard errors are not qualified for $(_prior_kind_label(fit)) fits"))
    f = fit.formula
    f === nothing && error("predict_parameters: this fit did not retain its formula")
    type in (:response, :link) || error("predict_parameters: `type` must be :response or :link")
    forms = Dict(f.forms)
    if fit.family isa ZeroOneBeta
        # `zoi` and `coi` are always estimated, intercept-only when the user wrote no formula
        # for them; `bf()` keeps only the formulas that were written (#1389).
        for (p, _) in fit.blocks
            p in (:zoi, :coi) && !haskey(forms, p) && (forms[p] = ConstantTerm(1))
        end
    end
    nd = _predict_prepare_newdata(f, newdata; context = "predict_parameters")
    # Same label-response handling as `predict` (CumulativeLogit univariate fits only).
    fit.family isa CumulativeLogit && f isa DrmFormula &&
        (nd = _predict_ignore_label_response(nd, f.response))
    nrows = _predict_table_nrows(nd)
    V = se ? vcov(fit) : nothing
    # A real LHS to dummy into `_design` for each parameter's RHS. The univariate
    # form has one response; the bivariate form has two (use response1 for the
    # σ/ρ placeholder RHS, exactly as the bivariate fitter does). The per-parameter
    # response symbol is chosen inline in the loop below (a conditional inner
    # function is not reliably bound in local scope).
    bivar = !(f isa DrmFormula)
    ndr = bivar ?
        _predict_data(nd, f.response1, f.response2) :
        _predict_data(nd, f.response)
    out = se ? Dict{Symbol,NamedTuple}() : Dict{Symbol,Vector{Float64}}()
    for (p, r) in fit.blocks
        if (p === :sd || startswith(String(p), "sdtarget_")) &&
           fit.family isa Union{Gaussian,Binomial,Poisson,NegBinomial2,TruncatedPoisson,TruncatedNegBinomial2,Gamma,Beta,BetaBinomial,Student,Tweedie,CumulativeLogit,LogNormal,SkewNormal,ZeroOneBeta} && f isa DrmFormula
            targets = _sd_target_parts(f)
            matches = filter(item -> _sd_target_block(
                item.target; disambiguate = length(targets) > 1,
            ) === p, targets)
            # One-target family routes retain the historical public `:sd`
            # block even when the formula uses an explicit coefficient
            # selector. That target is still unambiguous, so preserve the
            # stable output name instead of requiring the internal hash.
            p === :sd && isempty(matches) && length(targets) == 1 &&
                (matches = targets)
            length(matches) == 1 || throw(ArgumentError(
                "predict_parameters: could not resolve SD block `$p` to one random-effect target"))
            target = only(matches)
            grp, srhs = target.target.group, target.rhs
            gidx, G = _newdata_group_index(nd, grp)
            Zg, nmsd = _sd_group_design(f.response, srhs, ndr, gidx, G, grp;
                                        schema_cache = f.schema_cache, schema_key = target.key,
                                        store_schema = false)
            fitted_names = _block_coefnames(fit, p)
            nmsd == fitted_names || throw(ArgumentError(
                "predict_parameters: the SD design columns do not match the fitted coefficient schema"))
            eta = Zg * coef(fit, p)
            link_value = eta[gidx]
            structured_binomial = fit.family isa Binomial &&
                target.target.level in (:animal, :relmat)
            val = type === :link ? link_value : fit.family isa Binomial &&
                !structured_binomial ? _binomial_sd_scale(link_value) : exp.(link_value)
            if se
                Zrow = Zg[gidx, :]
                Vsd = view(V, r, r)
                var_eta = _delta_variances(Zrow, Vsd)
                se_value = sqrt.(max.(var_eta, 0.0))
                if type === :response
                    se_value .*= fit.family isa Binomial && !structured_binomial ?
                        _binomial_sd_scale_derivative(link_value) : val
                end
                out[p] = (; value = val, se = se_value)
            else
                out[p] = val
            end
            continue
        end
        if p === :sd_phylo && f isa DrmFormula
            targets = _sdphylo_parts(f)
            length(targets) == 1 || throw(ArgumentError(
                "predict_parameters: could not resolve phylogenetic SD block `$p` to one target"))
            grp, srhs = only(targets)
            gidx, G = _newdata_group_index(nd, grp)
            Zg, nmsd = _sd_group_design(f.response, srhs, ndr, gidx, G, grp;
                                        schema_cache = f.schema_cache,
                                        schema_key = :sd_phylo, store_schema = false)
            fitted_names = _block_coefnames(fit, p)
            nmsd == fitted_names || throw(ArgumentError(
                "predict_parameters: the phylogenetic SD design columns do not match the fitted coefficient schema"))
            eta = Zg * coef(fit, p)
            link_value = eta[gidx]
            val = type === :link ? link_value : fit.family isa Binomial ?
                _binomial_sd_scale(link_value) : exp.(link_value)
            if se
                Zrow = Zg[gidx, :]
                Vsd = view(V, r, r)
                var_eta = _delta_variances(Zrow, Vsd)
                se_value = sqrt.(max.(var_eta, 0.0))
                if type === :response
                    se_value .*= fit.family isa Binomial ?
                        _binomial_sd_scale_derivative(link_value) : val
                end
                out[p] = (; value = val, se = se_value)
            else
                out[p] = val
            end
            continue
        end
        if !haskey(forms, p)
            # Fitted distributional parameters omitted from `bf()` (e.g. implicit
            # `nu ~ 1` on Student) still live in `fit.blocks`; fitters use
            # `get(rhs, p, ConstantTerm(1))`. RE / cutpoint blocks stay skipped.
            (p in _UNIVARIATE_DPARS || p in _BIVARIATE_DPARS) || continue
        end
        resp = bivar ? (p === :mu2 ? f.response2 : f.response1) : f.response
        allow_sd_animal_slope = fit.family isa Union{Binomial,Gamma} && f isa DrmFormula &&
            any(item.target.level === :animal for item in _sd_target_parts(f))
        allow_sd_animal_slope |= fit.family isa Union{Poisson,NegBinomial2,Gaussian} && f isa DrmFormula &&
            any(item.target.level === :animal for item in _sd_target_parts(f))
        q2_label_ok = fit.family isa Union{Gaussian,Poisson,NegBinomial2}
        allow_gamma_animal_intercept_slope = fit.family isa Union{Gamma,Gaussian,Poisson,NegBinomial2} &&
            _animal_intercept_slope(forms[p]; allow_label = q2_label_ok) !== nothing
        allow_binomial_phylo_slope_only = fit.family isa Union{Binomial,Gamma} &&
            f isa DrmFormula && !isempty(_sdphylo_parts(f))
        allow_binomial_relmat_slope = fit.family isa Union{Binomial,Poisson,Gaussian,Gamma,NegBinomial2} &&
            f isa DrmFormula && any(
                item.target.level === :relmat for item in _sd_target_parts(f))
        allow_binomial_spatial_slope = fit.family isa Union{Binomial,Gaussian,Gamma,NegBinomial2} &&
            f isa DrmFormula && any(
                item.target.level === :spatial for item in _sd_target_parts(f))
        parameter_rhs = if p === :mu
            _strip_fitted_q2_terms(fit, forms[p])
        elseif p === :sigma
            _strip_sigma_struct_q2_terms(fit, forms[p])
        else
            get(forms, p, ConstantTerm(1))
        end
        if p === :mu && fit.family isa Binomial
            interaction = _binomial_phylo_interaction_parts(parameter_rhs)
            interaction === nothing || (parameter_rhs = interaction.fixed_rhs)
        end
        fixed_p, _, _, _ = _split_ranef(parameter_rhs; allow_phylo_slope = true,
                                       allow_animal_slope = allow_sd_animal_slope,
                                       allow_relmat_slope = allow_binomial_relmat_slope,
                                       allow_relmat_intercept_slope = fit.family isa Union{Gaussian,Poisson,NegBinomial2} &&
                                           _animal_intercept_slope(forms[p]; kind = relmat,
                                                                   allow_label = q2_label_ok) !== nothing,
                                       allow_labelled_intercept_slope = q2_label_ok,
                                       allow_spatial_slope = allow_binomial_spatial_slope,
                                       allow_phylo_slope_only = allow_binomial_phylo_slope_only,
                                       allow_animal_intercept_slope =
                                           allow_gamma_animal_intercept_slope,
                                       allow_temporal = true)   # #620 / temporal fits keep predicting
        off = nothing
        bivar || ((fixed_p, off) = _predict_offset(fit, fixed_p, nd, p))   # #1006
        Xp, ηp = _predict_design(fit, resp, fixed_p, ndr, p, f.schema_cache, off;
                                 drop_intercept = fit.family isa CumulativeLogit && p === :mu)   # #1000
        val = type === :link ? ηp : p === :sigma ? _scored_sigma(fit, ηp) :
              _param_response(fit.family, p, ηp)
        # A fit with an LKJ prior on rho12 or with `rho12_guard` has its own guard, not RHO_GUARD.
        gscale = p === :rho12 && type !== :link ? _rho12_guard(fit) / RHO_GUARD : 1.0
        gscale == 1.0 || (val = gscale .* val)
        if se
            se_p = _delta_se(Xp, view(V, r, r), ηp, type, fit.family, p)
            gscale == 1.0 || (se_p = gscale .* se_p)
            _blank_clamped_se!(se_p, fit, p, ηp, type, :predict_parameters)   # #1796
            out[p] = (; value = val, se = se_p)
        else
            out[p] = val
        end
    end
    return out
end

"""
    prediction_grid(reference::NamedTuple; n::Int = 50, kwargs...) -> NamedTuple

Build a `newdata` column table for [`predict`](@ref) / [`predict_parameters`](@ref)
by sweeping one or more predictors over supplied value ranges (their **Cartesian
product**) while holding every *other* predictor fixed at a reference value.

Pure data — no fitted model is needed, so it is trivially testable and composes
directly with `predict_parameters(fit, prediction_grid(...))`.

# Arguments
- `reference::NamedTuple`: the predictor columns to hold constant. Each held
  value is reduced to a scalar by this rule:
  * if `reference[col]` is a logical (`Bool` or `Union{Missing,Bool}`) array → its
    first non-missing value, as in drmTMB (an all-`missing` column gives `missing`; an
    empty `Bool` array gives `NaN`; an empty `Union{Missing,Bool}` array is an error);
  * if `reference[col]` is any other `AbstractArray` with element type `<: Number` → its
    `mean` (a `Union{Missing,Float64}` column does not qualify: it takes the next rule, so
    its `first` element, which may be `missing`);
  * if `reference[col]` is any other `AbstractArray` → its `first` element;
  * otherwise → the value itself (already a scalar).
  Held columns are broadcast to the product length.
  Leave out the grouping columns of random and structured terms: the mean of a numeric
  group id is not a fitted group, and `predict` refuses it.
- `n::Int = 50`: reserved for future default-range generation; currently unused
  (every swept predictor supplies its own explicit values via `kwargs`).
- `kwargs...`: each `predictor = values` gives a vector/range of values to sweep
  for that predictor. The output rows enumerate the full Cartesian product of the
  swept predictors. A swept predictor named in `reference` overrides (replaces)
  the held value.

# Returns
A `NamedTuple` of equal-length column vectors. With no swept predictors the grid
has a single row at the reference; with one swept predictor it is just that range
(others held); with several, the full Cartesian product.

The swept columns appear first (in `kwargs` order), then the remaining held
columns (in `reference` order).

# Example
```julia
g = prediction_grid((; x = randn(100)), x = range(-2, 2; length = 25))
length(g.x) == 25                       # a 25-row sweep over x

# Two swept predictors → Cartesian product (5 × 3 = 15 rows), z held at its mean:
g2 = prediction_grid((; x = [0.0], z = [1.0, 2.0, 3.0]), x = -2:1.0:2)
length(g2.x) == 5
all(==(2.0), g2.z)                       # z held at mean([1,2,3])

# Composes with a fit:
preds = predict_parameters(fit, g)       # Dict(:mu => …, :sigma => …) of length 25
```
"""
function prediction_grid(reference::NamedTuple; n::Int = 50, kwargs...)
    swept = NamedTuple(kwargs)
    swept_keys = keys(swept)

    # Reduce each held reference column to a scalar; skip any that are swept
    # (the swept values override the reference).
    held_pairs = Pair{Symbol,Any}[]
    for k in keys(reference)
        k in swept_keys && continue
        push!(held_pairs, k => _reference_scalar(reference[k]))
    end

    # Collect the swept value vectors (in kwarg order) and form the Cartesian
    # product. `Iterators.product` varies the FIRST argument fastest.
    swept_vals = [collect(swept[k]) for k in swept_keys]
    combos = isempty(swept_vals) ? [()] : vec(collect(Iterators.product(swept_vals...)))
    nrows = length(combos)

    cols = Pair{Symbol,Vector}[]
    for (i, k) in enumerate(swept_keys)
        push!(cols, k => [combo[i] for combo in combos])
    end
    for (k, v) in held_pairs
        push!(cols, k => fill(v, nrows))
    end
    return (; cols...)
end

# Reduce a held reference column to the scalar used across the grid: the first
# observed value of a logical array (`Bool <: Number`, so it needs its own methods),
# the mean of another array with element type `<: Number` (not `Union{Missing,<:Number}`),
# the first element of any other array, or the value itself. `centile_data` holds its
# logical columns through the same methods. An empty `Bool` array keeps its `NaN` mean.
_reference_scalar(v::AbstractArray{Bool}) = isempty(v) ? mean(v) : first(v)
_reference_scalar(v::AbstractArray{Union{Missing,Bool}}) =
    v[something(findfirst(!ismissing, v), firstindex(v))]
_reference_scalar(v::AbstractArray{<:Number}) = mean(v)
_reference_scalar(v::AbstractArray) = first(v)
_reference_scalar(v) = v

"""
    marginal_parameters(fit) -> Dict{Symbol,Vector{Float64}}

In-sample fitted per-observation distributional parameters, read straight from
the stored fit — a cheap accessor with no recomputation. Returns the mean(s) from
`fit.means` (`:mu`, or `:mu1`/`:mu2` for a bivariate fit) and every per-observation
scale / correlation parameter from `fit.scales` (e.g. `:sigma`, `:nu`, `:zi`,
`:hu`, `:zoi`, `:coi`; `:sigma1`/`:sigma2`/`:rho12` for a bivariate fit).

Despite the name, this accessor does not integrate over random effects or
recompute predictions. Stored values depend on the fitted route: some include
conditional random effects or use a mixture mean or another scale (see
[`fitted`](@ref)). In particular, Gaussian sparse phylogenetic routes and
LogNormal routes delegated to them can store conditional means. Use
[`predict_parameters`](@ref) for fixed-effect predictions with random and
structured effects set to zero; do not assume in-sample equality on every route.
For BetaBinomial fits with a random effect on `sigma`, `:sigma` here uses the
conditional log-sigma modes, while `predict_parameters()` reports the
population-level fixed-effect sigma predictor.

# Example
```julia
fit = drm(bf(@formula(y ~ 1 + x), @formula(sigma ~ 1 + x)), Gaussian(); data)
m = marginal_parameters(fit)
m[:mu]    == fit.means[:mu]
m[:sigma] == fit.scales[:sigma]
```
"""
function marginal_parameters(fit::DrmFit)
    out = Dict{Symbol,Vector{Float64}}()
    for (p, _) in fit.blocks
        if haskey(fit.means, p)        # mean parameter(s): :mu (univariate) / :mu1,:mu2 (bivariate)
            out[p] = fit.means[p]
        elseif haskey(fit.scales, p)   # scale / correlation parameters: :sigma(1/2), :rho12, family extras
            out[p] = fit.scales[p]
        end
    end
    return out
end

"""
    simulate(fit; nsim = 1, rule = :native, rng = default_rng(), newdata = nothing,
             re = :marginal, data = nothing, K = nothing, A = nothing,
             tree = nothing, coords = nothing)
    simulate(fit; rule = :drmtmb, seed = nothing, nsim = 1)

`simulate(fit; rule=:drmtmb, seed=42, nsim=2)` returns a named tuple with
columns `sim_1` and `sim_2`. Each replicate draws fresh group effects before
responses on the fitted rows. Zero-weight rows consume a draw and return
`missing`. All replicates share one local R-compatible random stream. Supply
a finite numeric seed that truncates to an integer from -2147483647 to
2147483647. Omitting it uses Julia's current random stream.

The drmTMB rule covers ordinary univariate Gaussian, LogNormal, Poisson,
Binomial, Gamma and negative binomial (NB2) ML fits with fixed effects or
one mean random intercept. It excludes sampling covariance, mixtures,
random scales and structured effects. Use the native rule for `rng`,
`newdata` and other simulation controls.

The default `rule = :native` draws parametric responses from the fitted model, the building
block of a parametric bootstrap and posterior-predictive checks. Each draw uses
the fitted fixed-effect mean and the fitted dispersion / scale parameters for
the family.

Random effects (`re`, #1092):
- `re = :marginal` (the default) draws FRESH random effects for every
  replicate from their fitted distribution, `u* ~ N(0, sd^2 K)`, adds them to
  the fixed-effect linear predictor and then draws the response. This is the
  same marginal simulator the parametric bootstrap uses (#459, #462), and it
  matches drmTMB's default `simulate(fit)` (`re.form = NA`). A random-effect
  fit needs `data =`, the table it was fitted to (and `tree` / `K` / `A` /
  `coords` for a structured term, as in [`bootstrap_ci`](@ref)), because the
  fit does not keep the grouping columns. Without `data`, or for a
  random-effect structure the marginal simulator does not cover, `simulate`
  throws an `ArgumentError` rather than fall back to `b = 0`. A correlated
  `(1 + x | g)` and an independent `(1 | g) + (0 + x | g)` on the mean are
  covered for Gaussian, Student, Poisson, NegBinomial2, Gamma, LogNormal and
  Beta; for Binomial slopes and most other slope shapes the call is refused
  (#1496). `data` must hold
  the rows used for the fit, and the draws come back in the row order of
  `data`. The rows may be in another order: the mean, the random-effect groups
  and the per-row scales (`sigma`, `nu`, `zi`, ...) are all taken from the rows
  of `data` (#1506). Two things still follow the fit's own row order and are
  not checked: Binomial trial counts, and which rows are dropped for a missing
  response. For those fits, pass `data` in the fitting order.
- `re = :zero` draws with every random effect set to zero (population level),
  which was the only behaviour before #1092. It needs no `data`. drmTMB has no
  such mode; its `re.form = NULL` (conditional on the fitted modes) has no
  counterpart here. Do not use `re = :zero` draws for a parametric bootstrap or
  a posterior-predictive check of random-effect variation: they carry no
  between-group signal.

A fit without random effects ignores `re` and `data`. A `temporal()` fit
always draws the full marginal model (a fresh chain per series), as before.

Return value (univariate / random-effect / meta models):
- `nsim == 1` → a length-`nobs` response `Vector` (back-compatible).
- `nsim  > 1` → a `nobs × nsim` `Matrix`, one independent replicate per column.

Only the rows used in the fit are simulated, as in drmTMB (#1352): a row dropped
for a missing response is not drawn, so the result has the same rows as
`fitted(fit)` and `nobs(fit)`. This holds for the default (no `newdata`) draw.

Bivariate Gaussian models return `Dict(:mu1=>…, :mu2=>…)` for `nsim == 1`, or a
length-`nsim` `Vector` of such `Dict`s for `nsim > 1` (a matrix of paired
responses is not well defined).

Supported families: Gaussian (univariate & bivariate), Student-t, SkewNormal,
Poisson (+ zero-inflated), TruncatedPoisson (+ hurdle), NegBinomial2 (+ zero-inflated / hurdle /
truncated), Beta, BetaBinomial, Binomial, Gamma, LogNormal, ZeroOneBeta,
Tweedie, and CumulativeLogit.

# Example
```julia
# No random effects: `simulate(fit)` draws on the training rows (length `nobs`).
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data)
y1  = simulate(fit)
Y   = simulate(fit; nsim = 100)   # `nobs × nsim` matrix

# `(1 | g)` (and any other random effect): pass the fitting table for the
# default marginal training-row draw (`re = :marginal`). Without `data`, bare
# `simulate(fit)` throws rather than fall back to `re = :zero`.
fit_re = drm(bf(@formula(y ~ x + (1 | g))), Poisson(); data = dat)
y2 = simulate(fit_re; data = dat)
y0 = simulate(fit_re; re = :zero)  # population level, no `data` needed

ys = simulate(fit; newdata = (x = [0.0, 1.0],))  # one row per `newdata` row
```

`newdata` (optional) is a NamedTuple / column table. Draws are population-level
(random / structured effects set to zero per `re`), one row per `newdata` row,
using [`predict_parameters`](@ref); a grouping column is not used and its levels are not
checked. Omit `newdata` to use the training design
(or `re = :zero` without `data` when random effects should be set to zero).
Temporal fits refuse `newdata`. Unlike [`predict`](@ref), `simulate` does not
accept `data`, `newdata`, or `nsim` as positional arguments; pass them by
keyword so a random-effects fit cannot confuse marginal training-row draws
(`data =`) with population-level draws (`newdata =`).
"""
function simulate(fit::DrmFit; nsim=1, newdata=nothing, rule=:native, seed=nothing, kwargs...)
    if rule === :drmtmb
        newdata === nothing && isempty(kwargs) || throw(ArgumentError(
            "drmTMB simulation uses fitted rows and takes only `seed` and `nsim`"))
        return _simulate_drmtmb(fit, nsim, seed)
    end
    rule === :native || throw(ArgumentError("`rule` must be :native or :drmtmb"))
    seed === nothing || throw(ArgumentError("`seed` requires `rule=:drmtmb`. Use `rng` for native simulation."))
    out = _simulate_all_rows(fit; nsim, newdata, kwargs...)
    newdata === nothing || return out
    return _simulate_on_used_rows(fit, out)
end

# `predict` takes `newdata` as its second argument and `simulate` does not (#1600), so name
# the keyword form instead of leaving a bare MethodError. On a random-effects fit, positional
# `simulate(fit, data)` is also ambiguous between `data =` (fresh random effects, `re = :marginal`)
# and `newdata =` (population level, `re = :zero`), so name both rather than steering the caller
# into `re = :zero` silently.
function simulate(fit::DrmFit, newdata, extra...; kwargs...)
    if newdata isa Integer && !(newdata isa Bool)
        rng_hint = isempty(extra) ? "" : ", rng = MersenneTwister(...)"
        if _simulate_needs_marginal(fit)
            throw(ArgumentError(
                "simulate(fit, nsim) is not supported; call " *
                "simulate(fit; nsim = $(newdata), data = data$(rng_hint)) for marginal draws " *
                "with fresh random effects, or " *
                "simulate(fit; nsim = $(newdata), re = :zero$(rng_hint)) for " *
                "population-level draws."))
        end
        throw(ArgumentError(
            "simulate(fit, nsim) is not supported; call " *
            "simulate(fit; nsim = $(newdata)$(rng_hint)) instead."))
    end
    if _is_temporal_fit(fit)
        throw(ArgumentError(
            "simulate(fit, newdata) is not supported, and temporal() fits do not accept " *
            "`newdata`; call simulate(fit) directly for marginal draws."))
    end
    if _simulate_needs_marginal(fit)
        throw(ArgumentError(
            "simulate(fit, newdata) is not supported; for a random-effects fit, call " *
            "simulate(fit; data = data) for marginal draws with fresh random effects on the " *
            "training rows (add `tree` / `K` / `A` / `coords` for a structured term), or " *
            "simulate(fit; newdata = newdata) for population-level (re = :zero) draws."))
    end
    throw(ArgumentError(
        "simulate(fit, newdata) is not supported; call simulate(fit; newdata = newdata) instead."))
end

# `simulate(fit)` returns the rows used in the fit (`nobs`), as drmTMB does (#1352): a row
# dropped for a missing response is not simulated. `_simulate_all_rows` keeps one draw per
# DATA row, which `bootstrap_ci` needs to merge a replicate back into the original table.
# A temporal (homtoep) fit that dropped missing responses marks the retained data rows in
# `fit.ranef.temporal.keep` rather than by `NaN` in `fit.obs`.
function _simulate_used_mask(fit::DrmFit)
    if _is_temporal_fit(fit)
        info = fit.ranef.temporal       # only the homtoep metadata has `keep`
        return hasproperty(info, :keep) ? info.keep : nothing
    end
    m = _used_row_mask(fit)
    # A Binomial row with zero trials has `NaN` for the observed proportion (0 / 0) but it IS a
    # fitted row (it counts in `nobs` and contributes nothing); only rows dropped by the
    # missing-data policy are cut. The draw there is zero.
    if m !== nothing && haskey(fit.scales, :trials)
        tr = fit.scales[:trials]
        length(tr) == length(m) && (m = m .| (tr .== 0))
    end
    # A fit that does not keep the trials (rebuilt from `data`) cannot tell a zero-trial row from a
    # dropped one by `fit.obs`; the rows used are exactly `nobs` of them, so a mask that does not
    # count to `nobs` is not the missing-data policy and cuts nothing.
    (m !== nothing && count(m) != fit.nobs) && return nothing
    return m
end
function _simulate_on_used_rows(fit::DrmFit, out::AbstractVector{<:Real})
    m = _simulate_used_mask(fit)
    (m === nothing || length(out) != length(m)) && return out
    return out[m]
end
function _simulate_on_used_rows(fit::DrmFit, out::AbstractMatrix)
    m = _simulate_used_mask(fit)
    (m === nothing || size(out, 1) != length(m)) && return out
    return out[m, :]
end
_simulate_on_used_rows(fit::DrmFit, out) = out

function _simulate_all_rows(fit::DrmFit; nsim::Integer = 1, rng = default_rng(), newdata = nothing,
                  re::Symbol = :marginal, data = nothing, K = nothing, A = nothing,
                  tree = nothing, coords = nothing)
    _is_fixed_prior_fit(fit) && fit.estim_method === :MAP && throw(ArgumentError("simulate: simulation from a $(_prior_kind_label(fit)) fit is not yet qualified"))
    nsim >= 1 || throw(ArgumentError("simulate requires nsim >= 1, got $nsim"))
    re in (:marginal, :zero) || throw(ArgumentError(
        "simulate: `re` must be :marginal (fresh random effects, the default) or " *
        ":zero (random effects set to zero), got :$re"))
    newdata !== nothing && data !== nothing && throw(ArgumentError(
        "simulate: pass either `data` (fitting rows, fresh random effects) or " *
        "`newdata` (new rows, population level with random effects set to zero), not both"))
    src = newdata === nothing ? (re === :zero ? _fit_random_effects_zero(fit) : fit) :
          _fit_for_simulate_newdata(fit, newdata)
    draw = if newdata === nothing && re === :marginal && _simulate_needs_marginal(fit)
        _simulate_marginal_draw(fit, data; K, A, tree, coords)
    else
        r -> _simulate_once(src, r)
    end
    nsim == 1 && return draw(rng)
    first_draw = draw(rng)
    if first_draw isa AbstractVector       # univariate: stack columns into a Matrix
        out = Matrix{eltype(first_draw)}(undef, length(first_draw), nsim)
        out[:, 1] = first_draw
        for s in 2:nsim
            out[:, s] = draw(rng)
        end
        return out
    else                                   # bivariate Dict: collect replicates
        reps = Vector{typeof(first_draw)}(undef, nsim)
        reps[1] = first_draw
        for s in 2:nsim
            reps[s] = draw(rng)
        end
        return reps
    end
end

# Does `simulate(fit)` (default `re = :marginal`) need the marginal simulator?
# True when any distributional formula carries a random or structured effect
# (`(… | g)`, `phylo` / `relmat` / `animal` / `spatial`, or an `sd(g) ~ …`
# part). `temporal()` fits already draw the full marginal model inside
# `_simulate_once`, so they are excluded. Read off the formula alone, because
# the fit does not keep the data (#1092).
function _simulate_needs_marginal(fit::DrmFit)
    _is_temporal_fit(fit) && return false
    f = fit.formula
    (f isa DrmFormula || f isa BivariateDrmFormula) || return false
    markers = (|, relmat, animal, phylo, spatial)
    for (k, rhs) in f.forms
        (startswith(String(k), "sd_") || startswith(String(k), "sdphy_")) && return true
        terms = rhs isa Tuple ? rhs : (rhs,)
        any(t -> t isa FunctionTerm && any(m -> t.f === m, markers), terms) && return true
    end
    return false
end

# Names of the `(… | g)` grouping columns, for the `simulate(fit)` refusal text.
# Best effort: returns "" when none can be read off the formula.
function _simulate_group_hint(fit::DrmFit)
    f = fit.formula
    (f isa DrmFormula || f isa BivariateDrmFormula) || return ""
    names = String[]
    try
        for (_, rhs) in f.forms
            for t in (rhs isa Tuple ? rhs : (rhs,))
                if t isa FunctionTerm && t.f === (|) && length(t.args) == 2
                    g = string(t.args[2])
                    g in names || push!(names, g)
                end
            end
        end
    catch e
        e isa InterruptException && rethrow()
        return ""
    end
    isempty(names) && return ""
    return " (" * join(names, ", ") * ")"
end

# The default random-effect draw: the bootstrap's marginal simulator (#459,
# #462). Refuse rather than draw at b = 0 when it cannot be built (#1092).
function _simulate_marginal_draw(fit::DrmFit, data; K = nothing, A = nothing,
                                 tree = nothing, coords = nothing)
    data === nothing && throw(ArgumentError(
        "simulate: this fit has random effects, and the fit does not keep the " *
        "grouping columns$(_simulate_group_hint(fit)). Use " *
        "`simulate(fit; data = <the data frame you fitted with>)` " *
        "(add `tree` / `K` / `A` / `coords` for a structured term), or " *
        "`simulate(fit; re = :zero)` to draw with the random effects set to zero"))
    sim = _marginal_simulator(fit, data; K, A, tree, coords)
    sim === nothing && throw(ArgumentError(
        "simulate: no marginal (fresh random effect) simulator is available for this " *
        "random-effect structure, or `data` does not match the fit; pass the fitting " *
        "`data` (and `tree` / `K` / `A` / `coords`), or `re = :zero` to draw with the " *
        "random effects set to zero"))
    return sim
end

# One CONDITIONAL draw from the stored `means` / `scales` (they contain the fitted modes on
# the older sd-formula engines). The bootstrap fallback without a fresh-draw simulator uses
# this, as `simulate(fit; re = :zero)` did before P9i.
function _simulate_conditional(fit::DrmFit, rng)
    _is_fixed_prior_fit(fit) && fit.estim_method === :MAP && throw(ArgumentError("simulate: simulation from a $(_prior_kind_label(fit)) fit is not yet qualified"))
    return _simulate_once(fit, rng)
end

# `re = :zero` without `newdata`: draw with every random effect set to zero. Most fits store
# the population-level `means[:mu]` / `scales[:sigma]` already. The older sd-formula engines
# store the CONDITIONAL values (the fitted modes are inside them) and keep the population value
# next to it: `:sigma_fixed` (Gaussian, Gamma, BetaBinomial and structured sigma routes) or
# `:sigma_population` (NB2) for sigma, and `:mu_population` for the mean. Swap those in, so the
# draw carries no random-effect variation, as documented (P9i). A Gaussian or LogNormal
# `phylo(1 | g)` fit keeps its population mean on `fit.ranef`, which `_fitted_component_mu`
# (the `fitted(fit; re = :zero)` helper) reads. A fit rebuilt over the rows with a missing
# response already holds population values for every row, so a shorter record is not used.
function _fit_random_effects_zero(fit::DrmFit)
    haskey(fit.means, :mu) || return fit
    n = length(fit.means[:mu])
    same_rows(v) = v === nothing || length(v) != n ? nothing : v
    psig = same_rows(get(fit.scales, :sigma_population, get(fit.scales, :sigma_fixed, nothing)))
    pmu = same_rows(fit.ranef isa LocOnlyRanef ? _fitted_component_mu(fit, :zero, :simulate) :
                    get(fit.scales, :mu_population, nothing))
    (psig === nothing && pmu === nothing) && return fit
    means = copy(fit.means)
    scales = copy(fit.scales)
    pmu === nothing || (means[:mu] = pmu)
    psig === nothing || (scales[:sigma] = psig)
    return DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov,
                  fit.loglik, fit.nobs, fit.converged, means, fit.obs, scales, fit.formula,
                  fit.nll, fit.nllgrad, nothing, fit.estim_method, fit.reml_loglik,
                  fit.ml_loglik, fit.marginal)
end

# Population-level (RE = 0) parameter table for `simulate(...; newdata)`. Rebuilds
# a shallow `DrmFit` whose `means` / `scales` have one row per `newdata` row so
# `_simulate_once` can reuse every family branch unchanged.
# Bookkeeping of the random-effect SD / sigma-field routes: training-length vectors
# (`:sd`, `:sigma_fixed`, group indices) and per-group vectors (`:sd_group`, modes,
# `sdtarget_*_group`). They describe the training data, have no per-row value for new
# rows, and `_simulate_once` reads none of them (it draws from `:sigma` / `:zi` / ...),
# so newdata simulation is population level, as for every other fit.
# `:trials` stays out of this skip: `simulate(newdata)` rebuilds it below.
# `:spatial_range` is not a training-length random-effect record; the loop
# still drops it through `_sigma_internal_key`.
_simulate_newdata_bookkeeping_key(k::Symbol) =
    _scales_bookkeeping_key(k) && k !== :spatial_range && k !== :trials

function _fit_for_simulate_newdata(fit::DrmFit, newdata)
    _is_temporal_fit(fit) && throw(ArgumentError(
        "simulate: `newdata` is not supported for temporal() fits"))
    fit.formula === nothing && error("simulate: this fit did not retain its formula")
    pp = _predict_parameters_zero_re(fit, newdata)
    n = length(first(values(pp)))
    n > 0 || throw(ArgumentError("simulate: `newdata` has no rows"))
    means = Dict{Symbol,Vector{Float64}}()
    scales = Dict{Symbol,Vector{Float64}}()
    for (k, v) in pp
        if k === :mu || k === :mu1 || k === :mu2
            means[k] = v
        else
            scales[k] = v
        end
    end
    for k in keys(fit.scales)
        haskey(scales, k) && continue
        startswith(String(k), "cond_") && continue   # conditional-mode record: population-level newdata has none
        # `:trials` is bookkeeping in `sigma()` but must be rebuilt for Binomial newdata.
        _scales_bookkeeping_key(k) && k !== :trials && continue
        _simulate_newdata_bookkeeping_key(k) && continue   # per-group / training-row records; the draw never reads them
        if k === :beta_mu
            haskey(pp, :mu) || throw(ArgumentError("simulate: ZeroOneBeta `newdata` needs a :mu prediction"))
            scales[k] = pp[:mu]
        elseif k === :trials
            scales[k] = _simulate_newdata_trials(fit, newdata, n)
        elseif k === :ordinal_eta
            haskey(pp, :mu) || throw(ArgumentError("simulate: CumulativeLogit `newdata` needs a :mu prediction"))
            scales[k] = pp[:mu]
        elseif k === :ordinal_cuts
            scales[k] = fit.scales[:ordinal_cuts]          # shared cutpoints, not per-row
        else
            src = fit.scales[k]
            if length(src) == 1 || (length(src) > 0 && length(unique(src)) == 1)
                scales[k] = fill(src[1], n)
            else
                throw(ArgumentError(
                    "simulate: `newdata` cannot recycle fitted `$k` " *
                    "(length $(length(src)), not constant)"))
            end
        end
    end
    return DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta, fit.vcov,
                  fit.loglik, n, fit.converged, means, fit.obs, scales, fit.formula,
                  fit.nll, fit.nllgrad, nothing, fit.estim_method, fit.reml_loglik,
                  fit.ml_loglik, fit.marginal)
end

function _simulate_newdata_trials(fit::DrmFit, newdata, n::Int)
    nd = _as_columntable(newdata)
    if haskey(nd, :trials)
        t = Float64.(vcat(nd.trials))   # a scalar is one row, as in `predict`
        length(t) == n || throw(ArgumentError(
            "simulate: newdata.trials length $(length(t)) != $n"))
        all(x -> isfinite(x) && x >= 0 && isinteger(x), t) || throw(ArgumentError(
            "simulate: newdata.trials must contain finite non-negative integers"))
        return t
    end
    src = _simulate_on_used_rows(fit, fit.scales[:trials])
    if length(src) == 1 || (length(src) > 0 && length(unique(src)) == 1)
        return fill(src[1], n)
    end
    throw(ArgumentError(
        "simulate: Binomial/BetaBinomial `newdata` needs a `trials` column when " *
        "the fitted trials are not constant"))
end

# One residual-level replicate (the per-draw kernel). Returns a response Vector
# for univariate / RE / meta fits, or a Dict(:mu1, :mu2) for bivariate Gaussian.
function _simulate_once(fit::DrmFit, rng; mu = nothing, sigma = nothing)
    fam = fit.family
    # Draw one value per ROW OF THE DESIGN, which is `length(fit.means[...])` --
    # NOT `fit.nobs`. The two coincide everywhere except the missing-response
    # routes, where `nobs` is deliberately the count that entered the likelihood
    # (54 on the #646 fixture) while `means`/`scales` are rebuilt over the full
    # design (60) by `_with_full_fixed_gaussian_rows` / `_with_full_response_rows`.
    # Drawing `nobs` normals and broadcasting them against the length-60 mean
    # threw `DimensionMismatch` on every replicate, so a bootstrap of any
    # masked-response fit failed with "all B bootstrap replicates failed" (#646).
    # The replicate response must span the full design in any case:
    # `_bootstrap_data` merges it back into the original table, which still has
    # all of its rows.
    if fam isa Gaussian && haskey(fit.scales, :sigma1)   # bivariate Gaussian
        μ1, μ2 = fit.means[:mu1], fit.means[:mu2]
        σ1, σ2, ρ = fit.scales[:sigma1], fit.scales[:sigma2], fit.scales[:rho12]
        n = length(μ1)
        z1 = randn(rng, n); z2 = randn(rng, n)
        return Dict(:mu1 => μ1 .+ σ1 .* z1,
                    :mu2 => μ2 .+ σ2 .* (ρ .* z1 .+ sqrt.(1 .- ρ .^ 2) .* z2))
    elseif fam isa Gaussian && _is_temporal_fit(fit)       # temporal(): fresh chain per series
        return _temporal_simulate(fit, rng)
    elseif fam isa Gaussian && haskey(fit.scales, :sigma) # univariate / RE / meta
        return fit.means[:mu] .+ fit.scales[:sigma] .* randn(rng, length(fit.means[:mu]))
    end
    # Non-Gaussian families: draw from the fitted distribution. μ is on the
    # response scale (fit.means[:mu]); per-row auxiliary parameters are stored in
    # `fit.scales` by the family fitters.
    # `mu` overrides the FITTED conditional mean. The parametric bootstrap needs to
    # draw at a mean built from freshly redrawn random effects, and it must reuse
    # this function's per-family draw logic rather than duplicate it (#462).
    # Private auxiliary override for joint location-scale bootstrap draws. It
    # retains the stored slot convention: NB2/Beta/BB use sigma, whereas the
    # canonical coupled Gamma route stores shape (as in quantile residuals).
    # Neither override mutates the fitted object.
    μ = mu === nothing ? fit.means[:mu] : mu
    n = length(μ)
    if fam isa Poisson
        if haskey(fit.scales, :zi)
            zi = fit.scales[:zi]
            return Float64[rand(rng) < zi[i] ? 0 : rand(rng, Distributions.Poisson(max(μ[i], 0.0))) for i in 1:n]
        elseif haskey(fit.scales, :hu)
            hu = fit.scales[:hu]
            return Float64[rand(rng) < hu[i] ? 0 : _rand_positive_poisson(rng, max(μ[i], eps())) for i in 1:n]
        end
        return Float64[rand(rng, Distributions.Poisson(max(m, 0.0))) for m in μ]
    elseif fam isa NegBinomial2
        σ = sigma === nothing ? _scale_vector(fit, :sigma) : sigma
        θ = @. 1 / (σ * σ)
        if haskey(fit.scales, :zi)
            zi = fit.scales[:zi]
            return Float64[rand(rng) < zi[i] ? 0 : rand(rng, Distributions.NegativeBinomial(θ[i], θ[i] / (θ[i] + μ[i]))) for i in 1:n]
        elseif haskey(fit.scales, :hu)
            hu = fit.scales[:hu]
            return Float64[rand(rng) < hu[i] ? 0 : _rand_positive_negbin(rng, θ[i], θ[i] / (θ[i] + μ[i])) for i in 1:n]
        end
        return Float64[rand(rng, Distributions.NegativeBinomial(θ[i], θ[i] / (θ[i] + μ[i]))) for i in 1:n]
    elseif fam isa TruncatedPoisson
        if haskey(fit.scales, :hu)
            hu = fit.scales[:hu]
            return Float64[rand(rng) < hu[i] ? 0 : _rand_positive_poisson(rng, max(μ[i], eps())) for i in 1:n]
        end
        return Float64[_rand_positive_poisson(rng, μ[i]) for i in 1:n]
    elseif fam isa TruncatedNegBinomial2
        σ = sigma === nothing ? _scale_vector(fit, :sigma) : sigma
        θ = @. 1 / (σ * σ)
        return Float64[_rand_positive_negbin(rng, θ[i], θ[i] / (θ[i] + μ[i])) for i in 1:n]
    elseif fam isa Beta
        σ = sigma === nothing ? _scale_vector(fit, :sigma) : sigma
        φ = @. 1 / (σ * σ)
        return Float64[rand(rng, Distributions.Beta(clamp(μ[i], eps(), 1 - eps()) * φ[i], (1 - clamp(μ[i], eps(), 1 - eps())) * φ[i])) for i in 1:n]
    elseif fam isa BetaBinomial
        σ = sigma === nothing ? _scale_vector(fit, :sigma) : sigma
        φ = @. 1 / (σ * σ)
        tr = _scale_vector(fit, :trials)
        # Missing training responses retain `NaN` trials so `_simulate_all_rows` keeps
        # data-row alignment; skip drawing them before `_simulate_on_used_rows` masks (Refs #2086).
        return Float64[
            isnan(tr[i]) ? NaN :
            rand(rng, Distributions.BetaBinomial(round(Int, tr[i]),
                clamp(μ[i], eps(), 1 - eps()) * φ[i],
                (1 - clamp(μ[i], eps(), 1 - eps())) * φ[i]))
            for i in 1:n
        ]
    elseif fam isa Binomial
        tr = _scale_vector(fit, :trials)
        # Missing training responses retain `NaN` trials; observed zero-trial rows have
        # `tr[i] == 0.0` and draw 0. Skip `NaN` positions before masking (Refs #2086).
        return Float64[
            isnan(tr[i]) ? NaN :
            rand(rng, Distributions.Binomial(round(Int, tr[i]), clamp(μ[i], eps(), 1 - eps())))
            for i in 1:n
        ]
    elseif fam isa Gamma
        σ = sigma === nothing ? _scale_vector(fit, :sigma) : sigma
        a = _gamma_sigma_is_shape(fit) ? σ : inv.(abs2.(σ))
        return Float64[rand(rng, Distributions.Gamma(a[i], μ[i] / a[i])) for i in 1:n]
    # `LogNormal`, `Student`, and `CumulativeLogit` draw via typed `DrmFit{...}`
    # methods in `bivariate_lognormal.jl`, `bivariate_student.jl`, and
    # `cumulative.jl` (generic branches here were unreachable; #1297).
    elseif fam isa ZeroOneBeta
        μb = _scale_vector(fit, :beta_mu)
        σ = _scale_vector(fit, :sigma); φ = @. 1 / (σ * σ)
        zoi = _scale_vector(fit, :zoi); coi = _scale_vector(fit, :coi)
        return Float64[_rand_zeroonebeta(rng, μb[i], φ[i], zoi[i], coi[i]) for i in 1:n]
    elseif fam isa Tweedie
        σ = _scale_vector(fit, :sigma)
        p = _scale_vector(fit, :nu)
        return Float64[_rand_tweedie(rng, μ[i], σ[i]^2, p[i]) for i in 1:n]
    elseif fam isa SkewNormal
        # Azzalini's stochastic representation. The PUBLIC parameters are the
        # MOMENT form (μ = mean of y, σ = SD of y, ν = slant α), so a draw has to
        # map to the internal (ξ, ω, α) of the density first. That mapping is the
        # SAME THREE LINES the likelihood uses (`_fit_skewnormal`'s `nll` inner
        # loop, src/skewnormal.jl) and is deliberately kept identical here: a
        # simulator that parameterised differently from the fitter would leave
        # the parametric bootstrap quietly wrong rather than loudly broken.
        #   δ = α/√(1+α²),  ω = σ/√(1 − 2δ²/π),  ξ = μ − ω·δ·√(2/π)
        #   y = ξ + ω·(δ·|u₀| + √(1−δ²)·v),   u₀, v ~ N(0,1) independent
        # μ honours the private `mu` override bound above (population-level mean),
        # exactly as the other non-Gaussian branches do.
        σ = _scale_vector(fit, :sigma)
        α = _scale_vector(fit, :nu)
        u0 = randn(rng, n); v = randn(rng, n)
        out = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            δ = α[i] / sqrt(1 + α[i]^2)
            ω = σ[i] / sqrt(1 - 2 * δ^2 / π)   # δ²<1 ⇒ 1−2δ²/π ∈ (1−2/π, 1] > 0
            ξ = μ[i] - ω * δ * sqrt(2 / π)
            out[i] = ξ + ω * (δ * abs(u0[i]) + sqrt(1 - δ^2) * v[i])
        end
        return out
    end
    error("simulate: not yet supported for $(typeof(fam)).")
end

function _scale_vector(fit::DrmFit, key::Symbol)
    haskey(fit.scales, key) || error("simulate: fitted $(typeof(fit.family)) object does not carry `$key`; refit with current DRModels.jl")
    return fit.scales[key]
end

function _rand_positive_poisson(rng, λ)
    for _ in 1:10_000
        y = rand(rng, Distributions.Poisson(λ))
        y > 0 && return y
    end
    return 1
end

function _rand_positive_negbin(rng, r, p)
    for _ in 1:10_000
        y = rand(rng, Distributions.NegativeBinomial(r, p))
        y > 0 && return y
    end
    return 1
end

function _rand_zeroonebeta(rng, μ, φ, zoi, coi)
    u = rand(rng)
    if u < zoi
        return rand(rng) < coi ? 1.0 : 0.0
    end
    m = clamp(μ, eps(), 1 - eps())
    return rand(rng, Distributions.Beta(m * φ, (1 - m) * φ))
end

function _rand_tweedie(rng, μ, φ, p)
    λ = μ^(2 - p) / (φ * (2 - p))
    γ = φ * (p - 1) * μ^(p - 1)
    sh = (2 - p) / (p - 1)
    N = rand(rng, Distributions.Poisson(λ))
    return N == 0 ? 0.0 : rand(rng, Distributions.Gamma(N * sh, γ))
end

function _rand_cumulative_logit(rng, η, cuts)
    K = length(cuts) + 1
    u = rand(rng)
    acc = 0.0
    for k in 1:K
        pk = k == 1 ? _logistic(cuts[1] - η) :
             k == K ? 1 - _logistic(cuts[end] - η) :
             _logistic(cuts[k] - η) - _logistic(cuts[k-1] - η)
        acc += max(pk, 0.0)
        u <= acc && return k
    end
    return K
end

# Shared NaN guard for the user-facing ml_loglik / reml_loglik accessors (same rule as `loglik`).
function _guard_loglik_field(ll::Float64, fit::DrmFit, accessor::AbstractString)
    _loglik_is_failed(ll, fit.converged) || return ll
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return NaN
    @warn "drm: $(accessor)(fit) is NaN because the fit failed (the stored value is $(ll), " *
          "a failed-objective sentinel or a runaway value, and converged = $(fit.converged)). " *
          "Check `convergence_status(fit)`. The raw stored value is `fit.$(accessor)`."
    return NaN
end

"""
    loglik(fit) -> Float64

Maximised log-likelihood of the fitted model.

For a **REML** fit (`drm(...; method = :REML)`) this returns the **restricted**
log-likelihood (`reml_loglik(fit)`). REML log-likelihoods are **not comparable
across different fixed-effect (mean) structures** — the error-contrast basis
differs — so do not use them for model selection across mean structures; the
`aic`/`bic`/`lrtest` guard enforces this. Use [`ml_loglik`](@ref) (the plain ML
log-likelihood at the REML estimate) when an ML-comparable value is needed.

A **failed** fit never returns its internal failed-objective sentinel (`-1e18`) or a
runaway value: when `fit.failed` is `true` (the stored log-likelihood is the sentinel,
non-finite, or `≥ 1e15` in magnitude on a fit with `converged = false`), `loglik` returns
`NaN` and warns. The raw stored number stays available as `fit.loglik`. A converged fit
is returned unchanged, however large its log-likelihood.

A fit whose [`convergence_status`](@ref) is `:not_converged` or `:degenerate` keeps its
finite stored value, and each call warns that the value is for inspection only. A
`:boundary` fit (a variance at zero, say) does not warn. [`aic`](@ref), [`bic`](@ref) and
[`deviance`](@ref) follow the same rule. For a fit made with `se = false` the check
evaluates the Hessian on every call; read `fit.loglik` inside a loop.
"""
function loglik(fit::DrmFit; rule::Symbol = :native)
    ll = fit.loglik
    if !fit.failed
        _unconverged_infocrit_warn(fit, "loglik"; rule = rule)
        return ll
    end
    get(task_local_storage(), :drm_quiet_boundary, false) === true && return NaN
    @warn "drm: loglik(fit) is NaN because the fit failed (the stored value is $(ll), " *
          "the optimiser's failed-objective sentinel or a runaway value, and converged = " *
          "$(fit.converged)). The estimates are not an optimum, so no log-likelihood, AIC or " *
          "BIC is reported. Rescale the data, simplify the model, or check `convergence_status(fit)`. " *
          "The raw stored value is `fit.loglik`."
    return NaN
end

"""
    loglikelihood(fit) -> Float64

The StatsAPI/StatsBase-facing alias for [`loglik`](@ref) — anything that
dispatches on the generic `loglikelihood` (from the `StatsAPI.StatisticalModel`
interface) can call it on a `DrmFit`. Returns exactly the same value as
`loglik(fit)`, with the same REML caveat.
"""
loglikelihood(fit::DrmFit; rule::Symbol = :native) = loglik(fit; rule = rule)

"""
    estimation_method(fit) -> Symbol

The estimator used to fit the model: `:ML` (default) or `:REML`
(`drm(...; method = :REML)`).
"""
estimation_method(fit::DrmFit) = fit.estim_method

"""
    reml_loglik(fit) -> Float64

The restricted (REML) log-likelihood. Returns `NaN` for an ML fit (REML was not
used). See [`loglik`](@ref) for the cross-structure-comparison caveat.

# Normalisation convention

For the **univariate** fixed-effect Gaussian location–scale REML and the
Gaussian mean `(1 | g)` REML, this value is the **normalised** Patterson–
Thompson restricted log-likelihood — the same convention lme4, glmmTMB and TMB
report, so it is directly comparable to `logLik()` from those packages.

The **bivariate q=2 and q=4 Laplace REML routes** (`src/reml_q2.jl`,
`src/reml_q4.jl` — reached via structured/phylo bivariate fits with
`method = :REML`) report the **same normalised scale**.

The normalised form includes `(n_β/2)·log(2π)`, where `n_β` counts the
marginalised fixed effects. For a q=4 phylogenetic model with `n_β = 6`, this
constant is `3·log(2π) ≈ 5.51`. Omitting it changes the reported likelihood,
but not the parameter estimates.

Every REML route in DRModels.jl uses this normalised form, matching lme4,
glmmTMB, TMB and drmTMB. See the `fit_q4_reml` docstring for the derivation and
the limits of the cross-engine comparison.
"""
function reml_loglik(fit::DrmFit)
    ll = fit.reml_loglik
    isnan(ll) && return ll          # NaN is the documented value for an ML fit: no warning
    return _guard_loglik_field(ll, fit, "reml_loglik")
end

"""
    ml_loglik(fit) -> Float64

The plain (unrestricted) maximum-likelihood log-likelihood. For an ML fit this
equals [`loglik`](@ref); for a REML fit it is the ML log-likelihood evaluated at
the REML parameter estimate — the value to use when an ML-comparable log-likelihood
is needed (e.g. across different mean structures).

Like [`loglik`](@ref), a failed fit (`converged = false` with a sentinel, non-finite or
runaway stored value) returns `NaN` with a warning; the raw number stays in `fit.ml_loglik`.
(`reml_loglik` follows the same rule.)
"""
ml_loglik(fit::DrmFit) = _guard_loglik_field(fit.ml_loglik, fit, "ml_loglik")

"""
    dof(fit) -> Int

Degrees of freedom — the number of estimated parameters (length of θ).
"""
dof(fit::DrmFit) = length(fit.theta)

# REML model-selection guard (issue #11): AIC/BIC built on a REML log-likelihood
# are only meaningful when comparing models with the SAME fixed-effect (mean)
# structure (REML compares variance structure, not mean structure). We cannot see
# the other model from a single-fit accessor, so we warn once that the value is
# only valid for variance-only comparisons. `lrtest`/`anova` (which see both fits)
# enforce the stronger, comparison-aware guard.
#
# `_reml_infocrit_warning_text` is factored out so the `drm_bridge` boundary
# (`_bridge_flatten` in bridge.jl, #624) can echo the SAME wording into the
# returned dict's `"warnings"` entry instead of only logging to the Julia
# console, which never reaches the R caller.
_reml_infocrit_warning_text(which::AbstractString) =
    "$which on a REML fit: REML log-likelihoods are only comparable across models with " *
    "the SAME fixed-effect (mean) structure (variance-only differences). For model " *
    "selection across mean structures, refit with method = :ML."

function _reml_infocrit_warn(fit::DrmFit, which::AbstractString)
    fit.estim_method === :REML && @warn(_reml_infocrit_warning_text(which), maxlog = 1)
    return nothing
end

# VA information-criterion guard (#136): `loglik` on a VA fit is an ELBO, so AIC /
# BIC / AICc are not defined and must not be mixed with Laplace criteria.
function _va_infocrit_guard(fit::DrmFit, which::AbstractString)
    fit.marginal === :VA && throw(ArgumentError(
        "$which on a VA fit is undefined: `loglik` carries an ELBO (a lower bound), " *
        "not a Laplace/GHQ marginal log-likelihood (#136). Do not mix VA and LA " *
        "information criteria. Compare ELBOs directly, or refit with `marginal = :LA`."))
    return nothing
end

"""
    aic(fit) -> Float64

Akaike information criterion, `-2·loglik + 2·dof`. Lower is better; compares
models fit by **ML** (not REML) on the same data.

On a **REML** fit this uses the restricted log-likelihood and is only valid for
comparing models that differ in **variance structure only** (same mean structure);
a one-time warning is emitted. Use ML for cross-mean-structure selection.

`aic` is unavailable for penalized `:MAP` fits because `loglik` is the
unpenalized data log-likelihood evaluated at a penalized estimate.
"""
function aic(fit::DrmFit; rule::Symbol = :native)
    value = _aic_value(fit)
    _unconverged_infocrit_warn(fit, "aic"; rule = rule)
    return value
end

# `aic` without the convergence warning, for callers that report the status themselves.
function _aic_value(fit::DrmFit)
    fit.estim_method === :MAP && fit.penalty !== nothing && throw(ArgumentError(
        "aic is unavailable for penalized MAP fits; refit without the penalty"))
    _va_infocrit_guard(fit, "aic")
    _reml_infocrit_warn(fit, "aic")
    _sentinel_infocrit_nan(fit, "aic") && return NaN
    return -2 * fit.loglik + 2 * length(fit.theta)
end

# Rows that carry a positive prior weight. Unweighted fits use `fit.nobs`, which
# already counts every row. Zero-weight rows stay in [`nobs`](@ref) and drop out
# of this count only (decision A, 29 Nov 2026; refs #1552, #931).
function _bic_effective_n(fit::DrmFit)
    w = fit.control_info === nothing ? nothing : fit.control_info.weights
    w === nothing && return fit.nobs
    return count(>(0), w)
end

"""
    bic(fit) -> Float64

Bayesian (Schwarz) information criterion, `-2·loglik + k·log(n)` with
`k = dof(fit)` and `n` the number of rows whose prior weight is `> 0` (every
row when the fit is unweighted). This `n` is not `sum(weights(fit))` and is
not [`nobs`](@ref) when some prior weights are zero: `nobs` counts those rows.

Prior weights are **not** frequency weights: a weighted fit and a row-expanded
dataset can share `loglik` and `aic` but not `bic` (drmTMB #1863, #1878).
On a **REML** fit this carries the same variance-only-comparison caveat as
[`aic`](@ref) and emits a one-time warning.

`bic` is unavailable for penalized `:MAP` fits because `loglik` is the
unpenalized data log-likelihood evaluated at a penalized estimate.
"""
function bic(fit::DrmFit; rule::Symbol = :native)
    value = _bic_value(fit)
    _unconverged_infocrit_warn(fit, "bic"; rule = rule)
    return value
end

function _bic_value(fit::DrmFit)
    fit.estim_method === :MAP && fit.penalty !== nothing && throw(ArgumentError(
        "bic is unavailable for penalized MAP fits; refit without the penalty"))
    _va_infocrit_guard(fit, "bic")
    _reml_infocrit_warn(fit, "bic")
    _sentinel_infocrit_nan(fit, "bic") && return NaN
    return -2 * fit.loglik + length(fit.theta) * log(_bic_effective_n(fit))
end

# A predictor-dependent random-effect SD block: `:sd` / `:sd_phylo` (Gaussian and the
# location-scale routes), `:sd_g` / `:sd_h` (two-group Binomial), or a typed target
# `:sdtarget_<id>` (structured and correlated-block SD regressions). Such fits have no
# single SD per grouping, and their `:recov` block (if any) holds correlation
# parameters only, not the Cholesky triple `re_sd` / `vc` decode.
function _has_sd_regression_block(fit)
    return any(fit.blocks) do (p, _)
        s = String(p)
        (p === :sd && !_is_intercept_only_sd_block(fit, p)) || p === :sd_phylo ||
            startswith(s, "sd_") || startswith(s, "sdtarget_")
    end
end

# The Binomial and Beta structured routes (`animal`, `relmat`, `spatial`, `phylo`) store the plain
# log SD of `animal(1 | g)` in a block named `:sd` whose only coefficient is the intercept. That is
# one SD per grouping, not an SD regression, so `vc` and `re_sd` read it (see
# `_intercept_only_sd`). Any covariate on the SD makes the block longer and keeps the refusal.
function _is_intercept_only_sd_block(fit, p::Symbol)
    p === :sd && hasproperty(fit, :coefnames) || return false
    k = findfirst(pair -> first(pair) === p, fit.coefnames)
    return k !== nothing && last(fit.coefnames[k]) == ["(Intercept)"]
end

# `(; group, sd)` for a fit whose only SD parameter is an intercept-only `:sd` block, else `nothing`.
# The grouping factor is read from the fitted `mu` formula (one structured term, or one `(1 | g)`),
# and `sd` is the SD the likelihood used (`fit.scales[:sd_group]`, which carries the smooth guard on
# the log SD), falling back to `exp` of the coefficient.
function _intercept_only_sd(fit)
    k = findfirst(pair -> first(pair) === :sd, fit.blocks)
    k === nothing && return nothing
    _is_intercept_only_sd_block(fit, :sd) || return nothing
    any(pair -> first(pair) in (:resd, :recov), fit.blocks) && return nothing
    fit.formula isa DrmFormula || return nothing
    rhs = get(Dict(fit.formula.forms), :mu, nothing)
    rhs === nothing && return nothing
    groups = Symbol[last(t) for t in _collect_structured(rhs)]
    if isempty(groups)
        _, re = _split_ranef(rhs)[1:2]
        groups = Symbol[last(t) for t in re]
    end
    length(groups) == 1 || return nothing
    j = only(last(fit.blocks[k]))
    sdg = get(fit.scales, :sd_group, nothing)
    sd = sdg isa AbstractVector && length(sdg) >= 1 ? Float64(first(sdg)) : exp(fit.theta[j])
    return (; group = only(groups), sd)
end

# A correlated block can be stored two ways in `:recov`. The Gaussian/Poisson-style routes
# keep a log-Cholesky triple (`g:L11`, `g:L22`, `g:L21`). The Binomial SD/partial-correlation
# route (`marginal = :Laplace`, and q >= 3 blocks) keeps one log SD per coefficient followed by
# the atanh partial correlations (`g:log_sd_<coef>` ..., `g:atanh_rho`). `re_sd` and `vc`
# must decode each its own way.
function _recov_is_sd_corr(fit)
    nms = first(cn[2] for cn in fit.coefnames if cn[1] === :recov)
    return !isempty(nms) && occursin(":log_sd_", first(nms))
end

# The Poisson / NegBinomial2 `marginal = :Laplace` (1 + x | g) route keeps the same three numbers
# as one-coefficient SD blocks (`:sd_intercept` -> `g:log_sd_intercept`, `:sd_slope` -> `g:log_sd_x`)
# plus a one-coefficient `:recov` block (`g:atanh_rho`). These are plain log SDs, not an SD
# regression and not a Cholesky triple. Keyed on the coefficient names. Returns
# `(group, labels, sds, covariance)` or `nothing` when the fit has a different layout.
function _split_logsd_decode(fit)
    ri = findfirst(cn -> cn[1] === :recov, fit.coefnames)
    ri === nothing && return nothing
    rn = fit.coefnames[ri][2]
    (length(rn) == 1 && endswith(rn[1], ":atanh_rho")) || return nothing
    grp = String(split(rn[1], ":")[1])
    sdblocks = [(p, r) for (p, r) in fit.blocks if startswith(String(p), "sd_")]
    length(sdblocks) == 2 || return nothing
    sds = Float64[]
    for (p, r) in sdblocks
        ci = findfirst(cn -> cn[1] === p, fit.coefnames)
        ci === nothing && return nothing
        nm = fit.coefnames[ci][2]
        (length(nm) == 1 && startswith(nm[1], grp * ":log_sd_")) || return nothing
        push!(sds, exp(fit.theta[first(r)]))
    end
    rho = _Q2_RHO_BOUND * tanh(fit.theta[first(last(fit.blocks[findfirst(pb -> pb[1] === :recov, fit.blocks)]))])
    Σ = [sds[1]^2 rho*sds[1]*sds[2]; rho*sds[1]*sds[2] sds[2]^2]
    return grp, ["intercept", "slope"], sds, Σ
end

# The Gaussian correlated block beside other random terms (gaussian_corr_crossed_sd.jl), e.g.
# `(1 + x | g) + (1 | h)`, stores one one-coefficient `sdtarget_<hex>` block per coefficient of each
# block (a plain log SD; the hex spells `group|iid|mu|member|none`), then that block's `theta(...)`
# correlation parameters (`:recov`, or `recov_<group>` when there are two blocks), then one such
# block per independent intercept. This is not an SD regression. Returns `(; blocks, extras)` with
# `blocks` a vector of `(group, labels, sds, covariance)` and `extras` a vector of `(group, sd)`, or
# `nothing` for any other layout. An `sd(...) ~ covariate` formula makes its block longer than the
# intercept, so it returns `nothing` and keeps the refusal.
function _corr_theta_decode(fit)
    blocks = NamedTuple[]; extras = NamedTuple[]; pending = NamedTuple[]
    for (p, r) in fit.blocks
        s = String(p)
        if startswith(s, "sdtarget_")
            nm = last(fit.coefnames[findfirst(cn -> cn[1] === p, fit.coefnames)])
            (length(r) == 1 && nm == ["(Intercept)"]) || return nothing
            parts = split(String(hex2bytes(s[(length("sdtarget_") + 1):end])), "|")
            (length(parts) == 5 && parts[2] == "iid" && parts[3] == "mu" && parts[5] == "none") ||
                return nothing
            push!(pending, (; group = String(parts[1]), member = String(parts[4]),
                              sd = exp(fit.theta[first(r)])))
        elseif p === :recov || startswith(s, "recov_")
            q = Int((1 + sqrt(1 + 8 * length(r))) / 2)
            (q * (q - 1) ÷ 2 == length(r) && length(pending) >= q) || return nothing
            blk = splice!(pending, (length(pending) - q + 1):length(pending))
            (all(b -> b.group == blk[1].group, blk) && blk[1].member == "intercept") || return nothing
            Lc = _q34_corr_chol(fit.theta[r], q)
            sds = [b.sd for b in blk]
            Σ = Diagonal(sds) * (Lc * transpose(Lc)) * Diagonal(sds)
            push!(blocks, (; group = blk[1].group,
                             labels = q == 2 ? ["intercept", "slope"] : [b.member for b in blk],
                             sds, covariance = Matrix{Float64}(Σ)))
        elseif !(p in (:mu, :sigma))
            return nothing
        end
    end
    isempty(blocks) && return nothing
    all(b -> b.member == "none", pending) || return nothing
    return (; blocks, extras = [(; group = b.group, sd = b.sd) for b in pending])
end

# Independent slope `(0 + x | g)` on the location–scale core. The solver pads a
# pinned axis, and the fit exports one log-SD in `:recov`, named `<group>:L11`.
# Returns `(; group, sd)` or `nothing` for every other `:recov` layout (the
# Cholesky triple, an atanh correlation, a partial-correlation block).
function _recov_scalar_logsd(fit, r)
    length(r) == 1 || return nothing
    nms = first(cn[2] for cn in fit.coefnames if cn[1] === :recov)
    length(nms) == 1 || return nothing
    nm = nms[1]
    endswith(nm, ":L11") || return nothing
    return (; group = first(split(nm, ":")), sd = exp(fit.theta[first(r)]))
end

# -> (group, labels, sds, covariance) for an SD/partial-correlation `:recov` block.
function _recov_sd_corr_decode(fit, r)
    nms = first(cn[2] for cn in fit.coefnames if cn[1] === :recov)
    q = count(n -> occursin(":log_sd_", n), nms)
    grp = split(first(nms), ":")[1]
    th = fit.theta[r]
    sds = _binomial_sd_scale(th[1:q])
    coefs = [String(split(n, ":log_sd_")[2]) for n in nms[1:q]]
    labels = q == 2 ? ["intercept", "slope"] : coefs
    L = _binomial_partial_correlation_cholesky(th[(q + 1):end], q)
    Σ = Diagonal(sds) * (L * transpose(L)) * Diagonal(sds)
    return grp, labels, sds, Matrix{Float64}(Σ)
end

"""
    re_sd(fit; scale = :native, tree = nothing) -> Dict{Symbol,Float64}

Estimated random-effect standard deviations, keyed by grouping factor. A
mean-axis random intercept (`y ~ x + (1|g)`) or independent slope
(`y ~ x + (0+x|g)`) is keyed by the bare group name and is on the mean's
linear-predictor (link) scale, which is the response scale only for an identity
link such as Gaussian's. An independent slope from the internal location–scale
core (`_fit_corr_locscale`, which `drm()` does not reach) stores that single log-SD as `:recov` `"<group>:L11"`; this function reports
`exp` of it under the bare group name, and `vc` reports the 1×1 variance
`L11²`. A scale-axis random intercept (`sigma ~ 1 + (1|g)`) is keyed
`<group>_logsigma` because that SD lives on the log-σ scale — the two are NOT
directly comparable, and the suffix keeps them distinct so a side-by-side read
is not silently mixing scales. A correlated random intercept+slope block
(`(1 + x | g)`) is keyed `<group>_intercept` and `<group>_slope`, consistent
with `sqrt.(diag(vc(fit)[:g]))`; the correlation itself is not returned here —
use [`vc`](@ref) for the full 2×2 covariance. A bivariate Gaussian fit with an
ordinary `(1 | p | g)` in both `mu1` and `mu2` is keyed `<group>_mu1` and
`<group>_mu2`: the two group SDs, each in the units of its own response, equal to
`sqrt.(diag(vc(fit)[:g]))`. The group correlation is in `vc(fit)[:g]`. Both
`scale` values give the same numbers for that fit, and no `tree` is needed.

## `scale` (#732, twin drmTMB#1272)

For a `phylo(1 | g)` grouping fitted on the default raw branch-length
covariance (`fit.phylo_scale === :covariance`: the sparse Gaussian-mean route on
a non-ultrametric tree and all non-Gaussian Laplace/GLMM phylo routes; the sparse
Gaussian-mean route on an ultrametric tree is on the correlation scale since #979),
`re_sd`'s default `scale = :native`
returns σ on that raw branch-length scale (tip variance = the tree's height
`h`). drmTMB instead reports the phylogenetic SD on the tip-correlation scale
(`ape::vcv(tree, corr = TRUE)`, tip variance 1 regardless of `h`); the two
quantities differ by the exact factor `sqrt(h)`
(`sd_drmTMB == re_sd(fit)[:g] * sqrt(phylo_tree_height(augmented_phy(tree)))`,
confirmed against `drmTMB` 0.7.1 to within optimiser tolerance on both a
Gaussian and a non-Gaussian (`CumulativeLogit`) phylo fit — see
`test/test_twin_gap_732.jl`).

Pass `scale = :drmtmb` and the SAME `tree` (or `newick` string) given to
`drm(...)` to get drmTMB's number directly instead of doing that conversion by
hand:

    re_sd(fit; scale = :drmtmb, tree = tree)

For a fit whose phylo/relmat term was instead built on the tip-correlation
matrix already (`fit.phylo_scale === :correlation`), `scale = :drmtmb` is a
no-op (that route's raw `re_sd` already matches drmTMB) and `tree` is not
required. `scale = :drmtmb` on a fit with no random effects returns the empty
`Dict`. `scale = :native` (the default) is unchanged from before this option
existed.
"""
function re_sd(fit::DrmFit; scale::Symbol = :native, tree = nothing)
    # Location–scale–scale fits (#544) model the RE SD with covariates, so a
    # single per-grouping SD is ill-defined — refuse rather than misreport.
    split_logsd = _split_logsd_decode(fit)
    corr_theta = _corr_theta_decode(fit)
    split_logsd === nothing && corr_theta === nothing && _has_sd_regression_block(fit) &&
        throw(ArgumentError("re_sd: this fit models the random-effect SD with covariates " *
            "(`sd(group) ~ …`), so a single SD per grouping is not defined. Use " *
            "`coef(fit, :sd)` for the log-SD coefficients."))
    scale in (:native, :drmtmb) ||
        throw(ArgumentError("re_sd: `scale` must be :native or :drmtmb, got $(repr(scale))."))
    d = Dict{Symbol,Float64}()
    # Bivariate Gaussian ordinary `(1 | p | g)`: the two group SDs of the 2x2 group covariance.
    # Its block is `:groupcov`, which the loop below does not read; there is no tree scale to convert.
    if _is_biv_ordinary_re_fit(fit)
        grp = String(fit.ranef.group)
        d[Symbol(grp * "_mu1")] = sqrt(fit.ranef.Sigma_g[1, 1])
        d[Symbol(grp * "_mu2")] = sqrt(fit.ranef.Sigma_g[2, 2])
        return d
    end
    # The same pair on sigma1 and sigma2: SDs of the group effects on the log sigma scale.
    if _is_biv_sigma_re_fit(fit)
        grp = String(fit.ranef.group)
        d[Symbol(grp * "_sigma1")] = sqrt(fit.ranef.Sigma_g[1, 1])
        d[Symbol(grp * "_sigma2")] = sqrt(fit.ranef.Sigma_g[2, 2])
        return d
    end
    isd = _intercept_only_sd(fit)
    isd === nothing || (d[isd.group] = isd.sd)
    if split_logsd !== nothing
        grp, labels, sds, _ = split_logsd
        for (lab, sd) in zip(labels, sds)
            d[Symbol(grp * "_" * lab)] = sd
        end
    end
    if corr_theta !== nothing
        for b in corr_theta.blocks, (lab, sd) in zip(b.labels, b.sds)
            d[Symbol(b.group * "_" * lab)] = sd
        end
        for e in corr_theta.extras
            d[Symbol(e.group)] = e.sd
        end
    end
    for (p, r) in fit.blocks
        (split_logsd !== nothing || corr_theta !== nothing) && p === :recov && continue
        if p === :resd
            nms = first(cn[2] for cn in fit.coefnames if cn[1] === :resd)
            for (j, nm) in enumerate(nms)
                d[Symbol(nm)] = exp(fit.theta[r[j]])
            end
        elseif p === :resd_mu || p === :resd_sigma
            name, sd = _phylo_block_sd(fit, p, r)
            d[name] = sd
        elseif p === :recov && (scalar = _recov_scalar_logsd(fit, r)) !== nothing
            d[Symbol(scalar.group)] = scalar.sd
        elseif p === :recov && _recov_is_sd_corr(fit)
            # Binomial correlated block on the SD/partial-correlation route: the block
            # holds log SDs and atanh partial correlations, not a Cholesky triple.
            grp, labels, sds, _ = _recov_sd_corr_decode(fit, r)
            for (lab, sd) in zip(labels, sds)
                d[Symbol(grp * "_" * lab)] = sd
            end
        elseif p === :recov
            # Same Cholesky decoding as vc(fit): l11 = intercept SD, and the
            # slope SD is sqrt(cc^2 + l22^2) (the (2,2) entry of L*L').
            a, b, cc = fit.theta[r]
            l11 = exp(a); l22 = exp(b)
            nm = first(cn[2] for cn in fit.coefnames if cn[1] === :recov)[1]   # "g:L11"
            grp = split(nm, ":")[1]
            d[Symbol(grp * "_intercept")] = l11
            d[Symbol(grp * "_slope")] = sqrt(cc^2 + l22^2)
        end
    end
    scale === :native && return d
    (isempty(d) || fit.phylo_scale === :correlation) && return d
    tree === nothing && throw(ArgumentError("re_sd: scale = :drmtmb needs `tree = ...` " *
        "(the SAME tree/newick passed to `drm(...)`) to convert the raw branch-length SD " *
        "to drmTMB's tip-correlation scale — see the `re_sd` docstring (#732)."))
    phy = tree isa AugmentedPhy ? tree : augmented_phy(tree)
    factor = sqrt(phylo_tree_height(phy))
    return Dict(k => v * factor for (k, v) in d)
end

# The one log-SD of a Gaussian phylo location-scale block, keyed as the `:resd` routes key it:
# the grouping factor for the field on `mu`, `<group>_logsigma` for the field on `sigma` (#2167).
function _phylo_block_sd(fit::DrmFit, p::Symbol, r)
    nm = first(cn[2] for cn in fit.coefnames if cn[1] === p)[1]   # "g:sd_mu" / "g:sd_sigma"
    grp = first(rsplit(nm, ":"; limit = 2))
    return Symbol(grp, p === :resd_sigma ? "_logsigma" : ""), exp(fit.theta[first(r)])
end

"""
    fixef(fit) -> Vector{Pair}

Fixed-effect coefficients per distributional parameter, with their names.
"""
fixef(fit::DrmFit) =
    [p => (names = ns, estimate = coef(fit, p)) for ((p, _), (_, ns)) in zip(fit.blocks, fit.coefnames)]


"""
    fixef(fit, param::Symbol)

Return the coefficient names and estimates for the named distributional
parameter as a named tuple. For example, `fixef(fit, :sigma)` extracts
the scale coefficients when the model has a `:sigma` block. Use
`fixef(fit)` to inspect all available blocks.
"""
function fixef(fit::DrmFit, param::Symbol)
    for (block, names) in fit.coefnames
        block === param && return (names = copy(names), estimate = coef(fit, param))
    end
    throw(ArgumentError("no fixed-effect block $param in fit (have $(first.(fit.coefnames)))"))
end

function Base.show(io::IO, fit::DrmFit)
    print(io, "DrmFit (", _family_name(fit.family), ", ", fit.nobs, " obs, ",
        is_converged(fit) ? "converged" : "NOT converged",
        _is_fixed_prior_fit(fit) && fit.estim_method === :MAP ? "; MAP; data logLik = " : "; logLik = ", round(_display_loglik(fit), digits = 2), ")")
    for (p, _) in fit.blocks
        print(io, "\n  ", p, ": ", join(string.(round.(coef(fit, p), digits = 3)), ", "))
    end
end
