# distribution_families.jl — DRM family markers backed by Distributions.jl types
# where both packages share a name (#1534). Re-exporting the Distributions types
# lets `using DRModels, Distributions` resolve one binding for simulation and for
# `drm(..., Poisson())` / `Gamma()` / `Beta()` / `LogNormal()` / `SkewNormal()`.

import Distributions
import Distributions: Poisson, Gamma, Beta, LogNormal, SkewNormal

export Poisson, Gamma, Beta, LogNormal, SkewNormal

# `drm` reads only the TYPE of a family object and estimates its parameters from the data,
# so a value such as `Poisson(3.0)` or `Gamma(2, 5)` would be ignored. Refuse it by name.
_check_family_object(fam) = nothing
_check_family_object(fams::Tuple) = foreach(_check_family_object, fams)
function _check_family_object(fam::Union{Poisson,Gamma,Beta,LogNormal,SkewNormal,Distributions.Binomial})
    default = typeof(fam).name.wrapper()
    Distributions.params(fam) == Distributions.params(default) && return nothing
    name = nameof(typeof(fam))
    throw(ArgumentError("drm: the family object `$name$(Distributions.params(fam))` carries its own " *
        "parameter values, and `drm` would ignore them: it estimates the parameters from the " *
        "data. Pass `$name()` instead" *
        (fam isa Distributions.Binomial ? " (trials go in the response, `cbind(successes, failures)`)." : ".")))
end

_family_hint(::Distributions.Normal) = "Pass `Gaussian()` instead."
_family_hint(::Distributions.Bernoulli) = "Pass `DRModels.Binomial()` with a 0/1 response."
_family_hint(::Distributions.NegativeBinomial) = "Pass `NegBinomial2()` instead."
_family_hint(::Distributions.TDist) = "Pass `Student()` instead."
_family_hint(::Distributions.BetaBinomial) = "Pass `DRModels.BetaBinomial()` instead."
_family_hint(::Distributions.Distribution) =
    "Choose a DRModels family constructor such as `Gaussian()`, `Student()` or `Poisson()`."

function _check_family_object(fam::Distributions.Distribution)
    name = nameof(typeof(fam))
    throw(ArgumentError("drm does not accept `Distributions.$name` as a family. " * _family_hint(fam)))
end

# Unsupported distributions cannot reach the guard inside a family-specific @drm_entry.
function drm(f::Union{DrmFormula,BivariateDrmFormula}, fam::Distributions.Distribution; kwargs...)
    _check_family_object(fam)
    # A valid marker can still lack a method for this formula (e.g. bivariate Poisson).
    throw(ArgumentError("drm does not support `$(nameof(typeof(fam)))()` with $(nameof(typeof(f)))."))
end
