# fitted_distribution — population Gaussian d/p/q (man/fitted_distribution.Rd).
# Includes response-specific Gaussian marginals under the explicit drmTMB rule.

using Distributions: Normal, cdf, ccdf, pdf, quantile

"""
    FittedDistribution

Population-level Gaussian distribution fitted by [`fitted_distribution`](@ref).

`params.mu` and `params.sigma` are the per-row mean and fitted residual SD.
For bivariate marginals, `params.V_known` is the additional sampling variance.
`d`, `p`, and `q` use the total variance for density, CDF and quantiles.
"""
struct FittedDistribution
    model_type::String
    status::String
    discrete::Bool
    has_atom::Bool
    atoms::Vector{Float64}
    params::Union{NamedTuple{(:mu, :sigma),NTuple{2,Vector{Float64}}},
                  NamedTuple{(:mu, :sigma, :V_known),NTuple{3,Vector{Float64}}}}
    d::Function
    p::Function
    q::Function
end

"""
    fitted_distribution(fit; newdata=nothing, response=nothing, rule=:native)
    fitted_distribution(fit, newdata, response; rule=:native)

Population-level fitted distribution of a univariate `Gaussian()` model, in
the fields documented for drmTMB's `fitted_distribution()`:

- `model_type` — `"gaussian"`
- `status` — `"reference"`
- `discrete`, `has_atom` — `false`
- `atoms` — empty
- `params` — per-row `mu` and `sigma` on the response scale
- `d`, `p`, `q` — vectorised density, cdf (`p(x; lower_tail=true)`), and
  quantile function

`newdata` follows [`predict_parameters`](@ref) with `type=:response`. Omit it
to use the rows the model was fitted on. Omit `response` for a univariate fit.

For a fixed-effect bivariate Gaussian ML fit, use
`fitted_distribution(fit; response=1, rule=:drmtmb)` or select response 2.
Fitted rows include that response's sampling variance in addition to
`sigma^2`. New rows use zero sampling variance, even if the training table
is passed as `newdata`. The sampling cross-covariance affects only the joint
distribution.

Only fixed-effect fits are covered. A univariate fit with a random or structured
term on `mu` or `sigma`, or with [`meta_V`](@ref), is refused with an `ArgumentError`:
its stored per-row values are not on the same footing as those computed for
`newdata`.

# Example
```julia
data = (; y = [0.2, 0.5, 1.1, 1.4], x = [-1.0, -0.5, 0.0, 0.5])
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
fd = fitted_distribution(fit)
fd.params.mu
fd.p(data.y)
```
"""
fitted_distribution(fit::DrmFit; newdata=nothing, kwargs...) =
    fitted_distribution(fit, newdata; kwargs...)
fitted_distribution(fit::DrmFit, newdata; response=nothing, rule=:native) =
    fitted_distribution(fit, newdata, response; rule)

function fitted_distribution(fit::DrmFit, newdata, response; rule=:native)
    if rule === :drmtmb && fit.formula isa BivariateDrmFormula
        response isa Real && !(response isa Bool) && response in (1, 2) || throw(ArgumentError(
            "fitted_distribution: select response 1 or 2 for a bivariate fit"))
        V = _biv_sampling_covariance(fit)
        m, s = response == 1 ? (:mu1, :sigma1) : (:mu2, :sigma2)
        if newdata === nothing
            mu, sigma = copy(fit.means[m]), copy(fit.scales[s])
        else
            pred = predict_parameters(fit, newdata; type=:response)
            mu, sigma = pred[m], pred[s]
        end
        V_known = newdata === nothing && V !== nothing ?
            copy(response == 1 ? V.v1 : V.v2) : zeros(length(mu))
        return _fitted_normal("biv_gaussian", (; mu, sigma, V_known),
                              hypot.(sigma, sqrt.(V_known)))
    end
    rule in (:native, :drmtmb) || throw(ArgumentError(
        "fitted_distribution: rule must be :native or :drmtmb"))
    mu, sigma = _fitted_gaussian_parameters(fit, newdata, response)
    return _fitted_normal("gaussian", (; mu, sigma), sigma)
end

function _fitted_normal(model_type, params, sigma)
    mu = params.mu
    dens = x -> _fitted_normal_map(mu, sigma, x, pdf)
    cdfun = (x; lower_tail::Bool = true) -> _fitted_normal_map(
        mu, sigma, x, lower_tail ? cdf : ccdf)
    qfun = x -> _fitted_normal_map(mu, sigma, x, quantile)
    return FittedDistribution(
        model_type, "reference", false, false, Float64[], params, dens, cdfun, qfun)
end

function _fitted_gaussian_parameters(fit::DrmFit, newdata, response)
    if !(fit.formula isa DrmFormula)
        throw(ArgumentError(
            "fitted_distribution: a bivariate model needs `response` in (1, 2). " *
            "This function implements the univariate Gaussian only."))
    end
    response === nothing || throw(ArgumentError(
        "fitted_distribution: `response` must be omitted for a univariate model " *
        "(got $response)."))
    fit.family isa Gaussian || throw(ArgumentError(
        "fitted_distribution: only Gaussian() is implemented (got $(typeof(fit.family)))."))
    _require_fixed_effect_gaussian(fit, "fitted_distribution")
    if newdata === nothing
        return copy(fit.means[:mu]), copy(fit.scales[:sigma])
    end
    pred = predict_parameters(fit, newdata; type = :response)
    return pred[:mu], pred[:sigma]
end

# With a random or structured term, `fit.means` / `fit.scales` hold conditional values on
# some routes and population values on others; a `meta_V` fit stores sqrt(v + sigma^2) there
# while `predict_parameters` returns sigma. Refuse both, so that the fitted rows and the same
# rows passed as `newdata` always give one distribution.
function _require_fixed_effect_gaussian(fit::DrmFit, who::AbstractString)
    for (p, rhs) in fit.formula.forms
        _rhs_has_random_term(rhs) && throw(ArgumentError(
            "$who: a fit with a random or structured term on `$p` is not implemented; " *
            "only fixed-effect Gaussian() fits are."))
        _, _, metav = _split_ranef(rhs)
        metav === nothing || throw(ArgumentError(
            "$who: a `meta_V(...)` fit is not implemented; only fixed-effect Gaussian() fits are."))
    end
    return nothing
end

function _fitted_normal_map(mu, sigma, x, f)
    xs = x isa Number ? fill(Float64(x), length(mu)) : collect(Float64, x)
    length(xs) == length(mu) || throw(ArgumentError(
        "fitted_distribution: length $(length(xs)) does not match the $(length(mu)) fitted rows."))
    return [f(Normal(mu[i], sigma[i]), xs[i]) for i in eachindex(mu)]
end

# Qualified entry points for the drmTMB Gaussian diagnostics. Keep the numerical
# definitions on the ordinary Julia methods so both call forms use the same fit.
module R
import ..DRModels

residuals(fit, type) = DRModels.residuals(fit; type, rule=:drmtmb)
residuals(fit; type) = residuals(fit, type)
fitted_distribution(fit, args...; kwargs...) =
    DRModels.fitted_distribution(fit, args...; kwargs..., rule=:drmtmb)
exceedance(fit, args...; kwargs...) =
    DRModels.exceedance(fit, args...; kwargs..., rule=:drmtmb)

predict(fit; newdata=nothing, kwargs...) = predict(fit, newdata; kwargs...)
function predict(fit, newdata; type, dpar, prob=(.025, .5, .975))
    type in (:quantile, "quantile") || throw(ArgumentError("expected type=\"quantile\""))
    p = prob isa Real ? (prob,) : prob
    p isa Union{Tuple,AbstractVector} && !isempty(p) && all(q -> q isa Real && 0 < q < 1, p) ||
        throw(ArgumentError("prob must contain probabilities strictly between 0 and 1"))
    response = if dpar in (:mu1, :sigma1, "mu1", "sigma1")
        1
    elseif dpar in (:mu2, :sigma2, "mu2", "sigma2")
        2
    else
        throw(ArgumentError("select a bivariate margin with dpar=mu1 or mu2"))
    end
    fd = fitted_distribution(fit, newdata; response)
    return reduce(hcat, [fd.q(q) for q in p])
end
end
