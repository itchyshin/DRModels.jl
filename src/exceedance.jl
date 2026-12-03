# exceedance — Pr(Y > threshold) for a univariate Gaussian
# (man/exceedance.Rd). A thin wrapper over the population cdf.

using Distributions: Normal, cdf, ccdf

"""
    ExceedanceVector

Row-wise exceedance probabilities. `calibrated` is `false`: these are the
fitted population probabilities, not a calibrated forecast.
"""
struct ExceedanceVector <: AbstractVector{Float64}
    values::Vector{Float64}
    calibrated::Bool
end
Base.size(v::ExceedanceVector) = size(v.values)
Base.getindex(v::ExceedanceVector, i::Int) = v.values[i]

"""
    exceedance(fit, threshold, newdata=nothing, lower_tail=false, response=nothing)

`Pr(Y > threshold)` for a univariate `Gaussian()` fit, the same call as
drmTMB's `exceedance(object, threshold, newdata, lower.tail, response)`.
`lower_tail=true` returns `Pr(Y ≤ threshold)`. The result is an
[`ExceedanceVector`](@ref) with `calibrated == false`.

`newdata` follows [`predict_parameters`](@ref) at `type=:response`. Omit it
to use the fitted rows. `response` must be omitted on a univariate model.

# Example
```julia
data = (; y = [0.2, 0.5, 1.1, 1.4], x = [-1.0, -0.5, 0.0, 0.5])
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
exceedance(fit, 1.0)
```
"""
function exceedance(fit::DrmFit, threshold::Real, newdata=nothing,
                    lower_tail::Bool=false, response=nothing)
    mu, sigma = _exceedance_gaussian_parameters(fit, newdata, response)
    t = Float64(threshold)
    values = Vector{Float64}(undef, length(mu))
    for i in eachindex(mu)
        dist = Normal(mu[i], sigma[i])
        values[i] = lower_tail ? cdf(dist, t) : ccdf(dist, t)
    end
    return ExceedanceVector(values, false)
end

function _exceedance_gaussian_parameters(fit::DrmFit, newdata, response)
    if !(fit.formula isa DrmFormula)
        throw(ArgumentError(
            "exceedance: a bivariate model needs `response` in (1, 2). " *
            "This function implements the univariate Gaussian only."))
    end
    response === nothing || throw(ArgumentError(
        "exceedance: `response` must be omitted for a univariate model (got $response)."))
    fit.family isa Gaussian || throw(ArgumentError(
        "exceedance: only Gaussian() is implemented (got $(typeof(fit.family)))."))
    if newdata === nothing
        return copy(fit.means[:mu]), copy(fit.scales[:sigma])
    end
    pred = predict_parameters(fit, newdata; type = :response)
    return pred[:mu], pred[:sigma]
end
