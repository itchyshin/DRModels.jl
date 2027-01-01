# refs #2163: `residuals(type = :quantile)` on a `marginal = :VA` fit. The fit keeps a
# per-group record (`scales[:va_inner_ratio]`) that the row-by-row residual loop must not read.

module Test2163VAQuantileResiduals

using DRModels
using Test, Random, StableRNGs
import Distributions
const DR = DRModels

function _data(rng, family; G, m)
    g = repeat(1:G, inner = m); x = randn(rng, G * m)
    eta = 0.4 .+ 0.3 .* x .+ (0.6 .* randn(rng, G))[g]
    mu = exp.(eta); p = 1 ./ (1 .+ exp.(-eta))
    y = [family isa DR.Poisson ? rand(rng, Distributions.Poisson(mu[i])) :
         family isa DR.NegBinomial2 ? rand(rng, Distributions.NegativeBinomial(3.0, 3 / (3 + mu[i]))) :
         family isa DR.Gamma ? rand(rng, Distributions.Gamma(3.0, mu[i] / 3)) :
         family isa DR.Beta ? rand(rng, Distributions.Beta(6p[i], 6 * (1 - p[i]))) :
         rand(rng, Distributions.Binomial(10, p[i])) for i in eachindex(mu)]
    family isa DR.Binomial &&
        return (s = Float64.(y), f = Float64.(10 .- y), x = x, g = g)
    return (y = Float64.(y), x = x, g = g)
end
_form(::DR.Poisson) = bf(@formula(y ~ x + (1 | g)))
_form(::DR.Binomial) = bf(@formula(cbind(s, f) ~ x + (1 | g)))
_form(family) = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1))

_resid(fit) = residuals(fit; type = :quantile, rng = StableRNG(7))

@testset "quantile residuals of a :VA fit: $(nameof(typeof(family)))" for family in
        (DR.Poisson(), DR.Binomial(), DR.NegBinomial2(), DR.Gamma(), DR.Beta())
    d = _data(StableRNG(2163), family; G = 10, m = 8)
    fit = drm(_form(family), family; data = d, marginal = :VA, se = false)
    r = _resid(fit)
    @test length(r) == 80
    @test all(isfinite, r)
    # The record is per group, so it has no part in the residuals.
    @test length(fit.scales[:va_inner_ratio]) == 10
    delete!(fit.scales, :va_inner_ratio)
    @test _resid(fit) == r
end

end # module
