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
    name = nameof(typeof(fam))
    pars = Distributions.params(fam)
    all(x -> x isa Real && isfinite(x), pars) ||
        throw(ArgumentError("drm: the family object `$name$pars` has non-finite parameters. Pass `$name()` instead."))
    pars == Distributions.params(default) && return nothing
    throw(ArgumentError("drm: the family object `$name$(Distributions.params(fam))` carries its own " *
        "parameter values, and `drm` would ignore them: it estimates the parameters from the " *
        "data. Pass `$name()` instead" *
        (fam isa Distributions.Binomial ? " (trials go in the response, `cbind(successes, failures)`)." : ".")))
end
