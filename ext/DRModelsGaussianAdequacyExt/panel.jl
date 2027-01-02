# This part is independent of the graphics backend. Both plots must use
# the same ordered sample, including the same exclusions before ranking.
import Distributions
import Random

function conditional_panel(fit::DRModels.DrmFit{DRModels.Gaussian}, kind;
                           seed=nothing, nsim=1, response=nothing)
    isnothing(response) && haskey(fit.obs, :mu) ||
        throw(ArgumentError("rule=:drmtmb requires a univariate Gaussian fit without a response selector"))
    nsim isa Integer && !(nsim isa Bool) && nsim > 0 ||
        throw(ArgumentError("nsim must be a positive integer"))

    # For continuous Gaussian data each realization has the same PIT.
    # Compute it once at the fitted modes. Both accessors use measured rows,
    # even when the stored response still contains missing-value sentinels.
    rng = isnothing(seed) ? Random.default_rng() : Random.Xoshiro(seed)
    z = DRModels.residuals(fit; type=:quantile, quantile_reference=:plugin, rng)
    w = DRModels.weights(fit)
    isnothing(w) || (z = z[w .> 0])
    ordered = sort!(filter(!isnan, z))
    q = Distributions.quantile.(Distributions.Normal(), DRModels._ppoints(length(ordered)))
    # Infinite observations occupy a rank in R, but have no drawable point.
    keep = isfinite.(ordered)
    sample = repeat(ordered[keep], nsim)
    theoretical = repeat(q[keep], nsim)
    n = count(keep)
    return (; sim=repeat(1:nsim; inner=n), rank=repeat(1:n, nsim),
            theoretical, sample, deviation=sample .- theoretical, kind)
end
