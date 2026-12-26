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
    exceedance(fit; threshold, newdata=nothing, lower_tail=false, response=nothing)
    exceedance(fit, threshold; newdata=nothing, lower_tail=false, response=nothing)
    exceedance(fit, threshold, newdata; lower_tail=false, response=nothing)
    exceedance(fit, threshold, newdata, lower_tail; response=nothing)
    exceedance(fit, threshold, newdata, lower_tail, response)

`Pr(Y > threshold)` for a univariate `Gaussian()` fit, the same call as
drmTMB's `exceedance(object, threshold, newdata, lower.tail, response)`.
`lower_tail=true` returns `Pr(Y ≤ threshold)`. The result is an
[`ExceedanceVector`](@ref) with `calibrated == false`.

`newdata` follows [`predict_parameters`](@ref) at `type=:response`. Omit it
to use the fitted rows. `response` must be omitted on a univariate model.

Only fixed-effect fits are covered, as in [`fitted_distribution`](@ref): a fit
with a random or structured term on `mu` or `sigma`, or with [`meta_V`](@ref),
is refused with an `ArgumentError`.

# Example
```julia
data = (; y = [0.2, 0.5, 1.1, 1.4], x = [-1.0, -0.5, 0.0, 0.5])
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
exceedance(fit, 1.0)
```
"""
function exceedance(fit::DrmFit, threshold::Real, newdata,
                    lower_tail::Bool, response)
    mu, sigma = _exceedance_gaussian_parameters(fit, newdata, response)
    values = Vector{Float64}(undef, length(mu))
    for i in eachindex(mu)
        values[i] = _exceedance_probability(threshold, mu[i], sigma[i], lower_tail)
    end
    return ExceedanceVector(values, false)
end

function exceedance(fit::DrmFit, threshold::Real, newdata,
                    lower_tail::Bool; response=nothing)
    return exceedance(fit, threshold, newdata, lower_tail, response)
end

function exceedance(fit::DrmFit, threshold::Real, newdata;
                    lower_tail::Bool=false, response=nothing)
    return exceedance(fit, threshold, newdata, lower_tail, response)
end

function exceedance(fit::DrmFit, threshold::Real; newdata=nothing,
                    lower_tail::Bool=false, response=nothing)
    return exceedance(fit, threshold, newdata, lower_tail, response)
end

function exceedance(fit::DrmFit; threshold::Real, newdata=nothing,
                    lower_tail::Bool=false, response=nothing)
    return exceedance(fit, threshold, newdata, lower_tail, response)
end

# (t - μ) / σ is formed in the threshold's precision, then the normal tail is
# Float64. `Float64(t)` first turns a one-unit gap above a mean of 1e16 into
# a zero residual (upper tail 1/2 instead of Φ̄(1)). Integers and rationals
# promote to Float64 on subtraction, so a lossy conversion is lifted to BigFloat.
function _exceedance_probability(threshold::Real, mu::Real, sigma::Real, lower_tail::Bool)
    if _exceedance_float64_exact(threshold)
        return _exceedance_normal_tail(Float64(threshold), mu, sigma, lower_tail)
    end
    # `Normal` rejects σ < 0. A zero scale stays on the point-mass tail below.
    Normal(mu, sigma)
    bits = _exceedance_work_bits(threshold, mu, sigma)
    return setprecision(BigFloat, bits) do
        t = threshold isa BigFloat ? threshold : BigFloat(threshold)
        if iszero(sigma)
            return _exceedance_normal_tail(t, mu, sigma, lower_tail)
        end
        z = Float64((t - mu) / sigma)
        return _exceedance_normal_tail(z, 0.0, 1.0, lower_tail)
    end
end

function _exceedance_normal_tail(t::Real, mu::Real, sigma::Real, lower_tail::Bool)
    dist = Normal(mu, sigma)
    p = lower_tail ? cdf(dist, t) : ccdf(dist, t)
    return Float64(p)
end

# NaN and ±Inf are already exact as Float64. A finite value is exact when it
# round-trips, so the historical Float64 tail is left unchanged.
function _exceedance_float64_exact(t::Real)
    isfinite(t) || return true
    ft = Float64(t)
    return isfinite(ft) && ft == t
end

_exceedance_work_bits(t::Real, mu::Real, sigma::Real) =
    max(_exceedance_sigbits(t), _exceedance_sigbits(mu), _exceedance_sigbits(sigma))

_exceedance_sigbits(x::Integer) = max(256, ndigits(BigInt(x), base=2) + 64)
_exceedance_sigbits(x::Rational) =
    max(_exceedance_sigbits(numerator(x)), _exceedance_sigbits(denominator(x)))
_exceedance_sigbits(x::BigFloat) = max(256, precision(x) + 64)
_exceedance_sigbits(x::Real) = 256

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
    _require_fixed_effect_gaussian(fit, "exceedance")
    if newdata === nothing
        return copy(fit.means[:mu]), copy(fit.scales[:sigma])
    end
    pred = predict_parameters(fit, newdata; type = :response)
    return pred[:mu], pred[:sigma]
end
