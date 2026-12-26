# fitted_distribution — population Gaussian d/p/q (man/fitted_distribution.Rd).
# Univariate Gaussian only. Parameters are the fixed-effect mean and scale.

using Distributions: Normal, cdf, ccdf, pdf, quantile

"""
    FittedDistribution

Population-level Gaussian distribution fitted by [`fitted_distribution`](@ref).

`params.mu` and `params.sigma` are the per-row mean and standard deviation on
the response scale. `d`, `p`, and `q` are the density, the cdf, and the
quantile function of that row-wise normal distribution.
"""
struct FittedDistribution
    model_type::String
    status::String
    discrete::Bool
    has_atom::Bool
    atoms::Vector{Float64}
    params::NamedTuple{(:mu, :sigma),Tuple{Vector{Float64},Vector{Float64}}}
    d::Function
    p::Function
    q::Function
end

"""
    fitted_distribution(fit; newdata=nothing, response=nothing)
    fitted_distribution(fit, newdata; response=nothing)
    fitted_distribution(fit, newdata, response)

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
to use the rows the model was fitted on. `response` must be omitted: it is
the bivariate marginal index, and this function covers the univariate model.

Only fixed-effect fits are covered. A fit with a random or structured term on
`mu` or `sigma`, or with [`meta_V`](@ref), is refused with an `ArgumentError`:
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
function fitted_distribution(fit::DrmFit, newdata, response)
    mu, sigma = _fitted_gaussian_parameters(fit, newdata, response)
    params = (mu = mu, sigma = sigma)
    dens = x -> _fitted_normal_map(mu, sigma, x, pdf)
    cdfun = (x; lower_tail::Bool = true) -> _fitted_normal_map(
        mu, sigma, x, lower_tail ? cdf : ccdf)
    qfun = x -> _fitted_normal_map(mu, sigma, x, quantile)
    return FittedDistribution(
        "gaussian", "reference", false, false, Float64[], params, dens, cdfun, qfun)
end

function fitted_distribution(fit::DrmFit, newdata; response=nothing)
    return fitted_distribution(fit, newdata, response)
end

function fitted_distribution(fit::DrmFit; newdata=nothing, response=nothing)
    return fitted_distribution(fit, newdata, response)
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
