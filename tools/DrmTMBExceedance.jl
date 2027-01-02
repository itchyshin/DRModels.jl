module DrmTMBExceedance

using DRModels: DRModels, CumulativeLogit, DrmFit, DrmFormula, ExceedanceVector,
    Gaussian, LogNormal, predict, predict_parameters
using Distributions: Logistic, cdf, ccdf

export DrmTMBExceedanceRule

"""
    DrmTMBExceedanceRule()

Select the drmTMB-style exceedance calculation shipped in this tool. The
three supported univariate families are Gaussian, LogNormal and CumulativeLogit.
"""
struct DrmTMBExceedanceRule end

"""
    exceedance(DrmTMBExceedanceRule(), fit, threshold; newdata=nothing,
               lower_tail=false, response=nothing)

Compute a plug-in probability for each row of a Gaussian, LogNormal or
CumulativeLogit fit. The default is `Pr(Y > threshold)`. With
`lower_tail=true` return `Pr(Y ≤ threshold)`. A scalar or one-element
vector is recycled. Longer vectors must have one threshold per output row.
For ordinal fits a fractional cutoff includes categories up to its floor.

Omit `newdata` to use the fitted rows and their conditional group modes.
Supply `newdata` for fixed-effect predictions with group effects set to zero.
The returned `ExceedanceVector` has `calibrated == false`. This method
covers univariate fits without known sampling variance, so leave `response`
unset. Fitted-row predictions require the fit to retain its conditional modes.

```julia
using DRModels
include("tools/DrmTMBExceedance.jl")
using .DrmTMBExceedance: DrmTMBExceedanceRule
data = (; y=[0.2, 0.4, 1.1, 1.2], x=[0.0, 1.0, 2.0, 3.0])
fit = drm(bf(@formula(y ~ x)), Gaussian(); data)
exceedance(DrmTMBExceedanceRule(), fit, 1.75; newdata=(x=[-1.0, 0.0, 1.0],))
```
"""
function DRModels.exceedance(::DrmTMBExceedanceRule, fit::DrmFit, threshold;
                             newdata=nothing, lower_tail::Bool=false, response=nothing)
    fit.formula isa DrmFormula || throw(ArgumentError(
        "exceedance: DrmTMBExceedanceRule requires a fitted univariate formula"))
    response === nothing || throw(ArgumentError(
        "exceedance: omit `response` for a univariate fit"))
    any(DRModels._rhs_has_meta_V(rhs) for (_, rhs) in fit.formula.forms) &&
        throw(ArgumentError("exceedance: DrmTMBExceedanceRule does not handle known sampling variance"))

    family = fit.family
    if family isa CumulativeLogit
        eta = isnothing(newdata) ? predict(fit; type=:link) : predict(fit, newdata; type=:link)
        cuts = fit.scales[:ordinal_cuts]
        thresholds = _row_thresholds(threshold, length(eta))
        values = [_ordinal_tail(t, m, cuts, lower_tail) for (t, m) in zip(thresholds, eta)]
    elseif family isa Union{Gaussian,LogNormal}
        params = isnothing(newdata) ? predict_parameters(fit) : predict_parameters(fit, newdata)
        # Request log-location. Fresh predictions return it without exponentiation.
        mu = if family isa LogNormal
            isnothing(newdata) ? predict(fit; type=:link) : predict(fit, newdata; type=:link)
        else
            params[:mu]
        end
        sigma = params[:sigma]
        thresholds = _row_thresholds(threshold, length(mu))
        if family isa LogNormal
            thresholds = (t <= 0 ? -Inf : log(t) for t in thresholds)
        end
        values = [DRModels._exceedance_probability(t, m, s, lower_tail)
                  for (t, m, s) in zip(thresholds, mu, sigma)]
    else
        throw(ArgumentError("exceedance: use Gaussian(), LogNormal() or CumulativeLogit() with this rule"))
    end
    return ExceedanceVector(values, false)
end

_row_thresholds(threshold::Real, n) = Iterators.repeated(threshold, n)
function _row_thresholds(threshold::AbstractVector{<:Real}, n)
    length(threshold) == 1 && return _row_thresholds(first(threshold), n)
    length(threshold) == n || throw(ArgumentError(
        "exceedance: expected one threshold or $n row thresholds, got $(length(threshold))"))
    return threshold
end
_row_thresholds(threshold, n) = throw(ArgumentError(
    "exceedance: supply a real threshold or a vector of real thresholds"))

function _ordinal_tail(t, eta, cuts, lower_tail)
    isnan(t) && return NaN
    t < 1 && return lower_tail ? 0.0 : 1.0
    t >= length(cuts) + 1 && return lower_tail ? 1.0 : 0.0
    z = cuts[floor(Int, t)] - eta
    return lower_tail ? cdf(Logistic(), z) : ccdf(Logistic(), z)
end

end
