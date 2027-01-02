module DrmTMBCoevolution

import DRModels
import DRModels: DrmFit, coevolution_cor, coevolution_vc, coevolution_summary

export DrmTMBScale

"""
    DrmTMBScale()

Report four-axis coevolution estimates on drmTMB's unit-height tree scale.
Pass this rule as the second argument to the ordinary DRModels accessors.
The one-argument methods keep the fitted units.

For a tree with common root-to-tip length `h`, the tip covariance in drmTMB
is the original tip covariance divided by `h`. To preserve the fitted joint
covariance, multiply the among-axis covariance by `h` and SDs by `sqrt(h)`.
Correlations, pair order and axis names stay the same. A supplied `relmat`
keeps its own units. Unequal tip depths admit no single conversion factor.

```julia
using DRModels
include("tools/DrmTMBCoevolution.jl")
using .DrmTMBCoevolution

# For a fitted Gaussian phylogenetic location-scale model:
rule = DrmTMBScale()
vc = coevolution_vc(fit, rule)
s = coevolution_summary(fit, rule)
r = coevolution_cor(fit, rule)
```
"""
struct DrmTMBScale end

function _multiplier(ranef, scale)
    provider = get(ranef, :structured_type, :phylo)
    provider === :relmat && return 1.0
    provider === :phylo || throw(ArgumentError(
        "DrmTMBScale supports phylo and relmat fits. Use the native report for $provider."))
    scale === :correlation && return 1.0
    scale === :covariance || throw(ArgumentError("Unknown fitted tree scale $scale."))
    phy = get(ranef, :phy, nothing)
    isnothing(phy) && throw(ArgumentError(
        "The fitted tree is missing. A unit-height report needs the original tip depths."))
    DRModels._phylo_tree_is_ultrametric(phy) || throw(ArgumentError(
        "Unequal tip depths need separate scale factors. Refit with the tip correlation matrix as relmat."))
    h = DRModels.phylo_tree_height(phy)
    isfinite(h) && h > 0 || throw(ArgumentError("Fitted tree height must be finite and positive."))
    return h
end

"""Return named variances and SDs and the covariance matrix on the drmTMB scale."""
function coevolution_vc(fit::DrmFit, ::DrmTMBScale)
    vc = coevolution_vc(fit)
    h = _multiplier(fit.ranef, fit.phylo_scale)
    h == 1 && return vc
    return merge(vc, (; variance=Dict(a => v * h for (a, v) in vc.variance),
                       sd=Dict(a => v * sqrt(h) for (a, v) in vc.sd),
                       cov=vc.cov * h))
end

"""Return the drmTMB-scaled axis and pair summaries in the native order."""
function coevolution_summary(fit::DrmFit, ::DrmTMBScale)
    s = coevolution_summary(fit)
    h = _multiplier(fit.ranef, fit.phylo_scale)
    h == 1 && return s
    return merge(s, (; variance=s.variance * h, sd=s.sd * sqrt(h),
                      covariance=s.covariance * h, cov=s.cov * h))
end

"""Return the fitted correlation matrix, which is invariant to the tree units."""
function coevolution_cor(fit::DrmFit, ::DrmTMBScale)
    r = coevolution_cor(fit)
    _multiplier(fit.ranef, fit.phylo_scale)
    return r
end

end
