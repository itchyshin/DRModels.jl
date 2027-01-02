# exceedance — Pr(Y > threshold) for a univariate fit (man/exceedance.Rd).
# A thin wrapper over the per-row cdf: conditional on the random-effect modes
# on the fitted rows, population level on `newdata`, as drmTMB does.

using Distributions: Distributions, Normal, cdf, ccdf

"""
    ExceedanceVector

Row-wise exceedance probabilities. `calibrated` is `false`: these are plug-in
probabilities at the fitted parameters, not a calibrated forecast.
"""
struct ExceedanceVector <: AbstractVector{Float64}
    values::Vector{Float64}
    calibrated::Bool
end
Base.size(v::ExceedanceVector) = size(v.values)
Base.getindex(v::ExceedanceVector, i::Int) = v.values[i]

"""
    exceedance(fit; threshold, newdata=nothing, lower_tail=false, response=nothing, rule=:native)
    exceedance(fit, threshold; newdata=nothing, lower_tail=false, response=nothing, rule=:native)
    exceedance(fit, threshold, newdata, lower_tail, response; rule=:native)

`Pr(Y > threshold)` for each row of a univariate fit, the same call as
drmTMB's `exceedance(object, threshold, newdata, lower.tail, response)`.
`lower_tail=true` returns `Pr(Y ≤ threshold)`. The result is an
[`ExceedanceVector`](@ref) with `calibrated == false`.

`threshold` is one number, or a vector with one value per row. It is on the
response scale: a count for `Binomial()` and `BetaBinomial()`, a category code
`1:K` for `CumulativeLogit()` (a fractional cutoff is floored, so
`Pr(Y ≤ 1.75) = Pr(Y ≤ 1)`).

The parameters are those drmTMB uses:

- `newdata` omitted: the fitted rows, **conditional** on the random-effect
  modes, as in [`predict`](@ref)`(fit)`. A route that does not keep its modes
  throws an `ArgumentError`. A fixed-effect `Gaussian()` fit returns every row of
  the data, including rows whose response is missing; other fits return the rows
  used in the fit.
- `newdata` given: **population level**, with random and structured effects at
  zero, as in [`predict_parameters`](@ref)`(fit, newdata)`. It is not averaged
  over the random effect. `Binomial()` and `BetaBinomial()` also need a
  `trials` column.

Covered families: `Gaussian()`, `LogNormal()`, `CumulativeLogit()`,
`Student()`, `Gamma()`, `Beta()`, `Poisson()`, `NegBinomial2()`, `Binomial()`
and `BetaBinomial()`. Other families, zero-inflated and hurdle fits,
[`meta_V`](@ref) fits and bivariate fits throw an `ArgumentError`. `response`
must be omitted on a univariate model.

For a bivariate Gaussian marginal use `rule=:drmtmb` and `response=1` or
`response=2`. The probabilities use the same sampling variance as
[`fitted_distribution`](@ref). `rule=:drmtmb` covers fixed-effect fits only; the
coverage above is that of the default `rule=:native`.

# Example
```julia
data = (; y = [0.2, 0.5, 1.1, 1.4], x = [-1.0, -0.5, 0.0, 0.5])
fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
exceedance(fit, 1.0)
exceedance(fit, 1.0, (x = [0.0, 1.0],))
```
"""
exceedance(fit::DrmFit; threshold, kwargs...) = exceedance(fit, threshold; kwargs...)
exceedance(fit::DrmFit, threshold; newdata=nothing, kwargs...) =
    exceedance(fit, threshold, newdata; kwargs...)
function exceedance(fit::DrmFit, threshold, newdata; lower_tail=nothing,
                    var"lower.tail"=nothing, rule=:native, response=nothing)
    if var"lower.tail" !== nothing
        rule === :drmtmb && lower_tail === nothing || throw(ArgumentError(
            "exceedance: use lower.tail only with rule=:drmtmb and omit lower_tail"))
        lower_tail = var"lower.tail"
    end
    return exceedance(fit, threshold, newdata, something(lower_tail, false), response; rule)
end
exceedance(fit::DrmFit, threshold, newdata, lower_tail::Bool; response=nothing, rule=:native) =
    exceedance(fit, threshold, newdata, lower_tail, response; rule)

function exceedance(fit::DrmFit, threshold, newdata, lower_tail::Bool, response; rule=:native)
    if rule === :drmtmb
        fd = fitted_distribution(fit, newdata, response; rule)
        return ExceedanceVector(fd.p(threshold; lower_tail), false)
    end
    rule === :native || throw(ArgumentError("exceedance: rule must be :native or :drmtmb"))
    return _exceedance_native(fit, threshold, newdata, lower_tail, response)
end

function _exceedance_native(fit, threshold::Union{Real,AbstractVector{<:Real}},
                            newdata, lower_tail, response)
    _check_exceedance_fit(fit, response)
    probability = _exceedance_rows(fit, newdata)
    n = length(probability.rows)
    if threshold isa AbstractVector && !(length(threshold) in (1, n))
        throw(ArgumentError(
            "exceedance: `threshold` must have length 1 or one value per row ($n)."))
    end
    values = Vector{Float64}(undef, n)
    for (j, i) in enumerate(probability.rows)
        t = threshold isa Real ? threshold :
            length(threshold) == 1 ? only(threshold) : threshold[begin + j - 1]
        values[j] = probability.p(i, t, lower_tail)
    end
    return ExceedanceVector(values, false)
end

const _EXCEEDANCE_FAMILIES = Union{Gaussian,LogNormal,CumulativeLogit,Student,Gamma,Beta,
                                   Poisson,NegBinomial2,Binomial,BetaBinomial}

function _check_exceedance_fit(fit::DrmFit, response)
    fit.formula isa DrmFormula || throw(ArgumentError(
        "exceedance: a bivariate model is not implemented; only univariate fits are."))
    response === nothing || throw(ArgumentError(
        "exceedance: `response` must be omitted for a univariate model (got $response)."))
    fit.family isa _EXCEEDANCE_FAMILIES || throw(ArgumentError(
        "exceedance: $(nameof(typeof(fit.family))) is not implemented."))
    any(k -> haskey(fit.scales, k), (:zi, :hu)) && throw(ArgumentError(
        "exceedance: zero-inflated and hurdle fits are not implemented."))
    any(_rhs_has_meta_V, last.(fit.formula.forms)) && throw(ArgumentError(
        "exceedance: a `meta_V(...)` fit is not implemented."))
    return nothing
end

# `(; rows, p)`: the row indices, and `p(row, threshold, lower_tail)`.
function _exceedance_rows(fit::DrmFit, newdata)
    fam = fit.family
    if fam isa CumulativeLogit
        eta = newdata === nothing ? predict(fit; type = :link) :
              predict(fit, newdata; type = :link)
        cuts = _cumulative_cuts(coef(fit, :cutpoints))
        return (rows = eachindex(eta),
                p = (i, t, lower) -> _exceedance_ordinal(t, eta[i], cuts, lower))
    end
    # A fixed-effect Gaussian keeps every stored row, including rows whose response is
    # missing; `predict` returns only the rows used in the fit.
    if fam isa Gaussian && newdata === nothing &&
       !any(_rhs_has_random_term, last.(fit.formula.forms))
        mu, sigma = fit.means[:mu], fit.scales[:sigma]
        return (rows = eachindex(mu),
                p = (i, t, lower) -> _exceedance_probability(t, mu[i], sigma[i], lower))
    end
    # `mu` on the scale of `fit.means[:mu]`, which for LogNormal is the median.
    mu = newdata !== nothing ? predict_parameters(fit, newdata)[:mu] :
         predict(fit; type = fam isa LogNormal ? :median : :response)
    scales = _exceedance_scales(fit, newdata, length(mu))
    if fam isa Gaussian
        sigma = scales[:sigma]
        return (rows = eachindex(mu),
                p = (i, t, lower) -> _exceedance_probability(t, mu[i], sigma[i], lower))
    end
    gsis = _gamma_sigma_is_shape(fit)
    dist = i -> _conditional_dist(fam, i; μ = mu, scales = scales, obs = nothing,
                                  gamma_sigma_is_shape = gsis)
    return (rows = eachindex(mu),
            p = (i, t, lower) -> _exceedance_tail(dist(i), t, lower))
end

# The other per-row parameters of the family's distribution.
function _exceedance_scales(fit::DrmFit, newdata, n::Int)
    fam = fit.family
    names = fam isa Student ? (:sigma, :nu) :
            fam isa Union{Poisson,Binomial} ? () : (:sigma,)
    pred = newdata === nothing || isempty(names) ? nothing : predict_parameters(fit, newdata)
    scales = Dict{Symbol,Vector{Float64}}()
    for p in names
        value = pred === nothing ? _fitted_row_parameter(fit, p, n) : pred[p]
        value === nothing && throw(ArgumentError(
            "exceedance: this fit does not keep `$p` for each fitted row; pass `newdata` " *
            "for the values with random effects at zero."))
        scales[p] = value
    end
    fam isa Union{Binomial,BetaBinomial} &&
        (scales[:trials] = _exceedance_trials(fit, newdata, n))
    return scales
end

function _exceedance_trials(fit::DrmFit, newdata, n::Int)
    newdata === nothing && return _fitted_used_rows(fit, fit.scales[:trials])
    hasproperty(newdata, :trials) || throw(ArgumentError(
        "exceedance: this fit needs the number of trials for every new row; add a " *
        "`trials` column to `newdata`."))
    trials = collect(Float64, newdata.trials)
    length(trials) == n || throw(ArgumentError(
        "exceedance: the `trials` column of `newdata` must have one value per row ($n)."))
    return trials
end

# Pr(Y ≤ k) = logistic(θ_k − η), k = floor(t): drmTMB's `drm_cumulative_logit_p`.
function _exceedance_ordinal(t::Real, eta::Real, cuts, lower_tail::Bool)
    isnan(t) && return NaN
    k = floor(t)
    k < 1 && return lower_tail ? 0.0 : 1.0
    k > length(cuts) && return lower_tail ? 1.0 : 0.0
    z = cuts[Int(k)] - eta
    return _logistic(lower_tail ? z : -z)
end

# A discrete cdf is taken at floor(t), formed in the threshold's own precision.
function _exceedance_tail(dist, t::Real, lower_tail::Bool)
    isnan(t) && return NaN
    isinf(t) && return (t > 0) == lower_tail ? 1.0 : 0.0
    x = Float64(dist isa Distributions.DiscreteUnivariateDistribution ? floor(t) : t)
    return Float64(lower_tail ? cdf(dist, x) : ccdf(dist, x))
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
