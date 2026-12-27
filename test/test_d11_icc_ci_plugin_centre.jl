# Decision D11: delta Wald CI for icc, repeatability and heritability is centred
# on the plug-in estimate `estimate ± z*se` (clamped to [0, 1]), matching drmTMB,
# rather than on `corrected = estimate + bias`.
using DRModels, Test, Random
using Distributions: Normal, quantile

@testset "D11: icc / repeatability delta CI centred on plug-in estimate" begin
    rng = MersenneTwister(1821)
    G = 25; m = 6; n = G * m
    g = repeat(1:G, inner = m)
    x = randn(rng, n)
    b = 0.5 .* randn(rng, G)
    y = 1.0 .+ 0.4 .* x .+ b[g] .+ 0.8 .* randn(rng, n)
    fit = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data = (; y, x, g = string.(g)))
    z = -quantile(Normal(), (1 - 0.95) / 2)
    for fn in (icc, repeatability)
        r = fn(fit; level = 0.95)
        @test isfinite(r.estimate) && isfinite(r.se) && isfinite(r.bias)
        @test abs(r.bias) > 1e-4
        @test 0.0 < r.ci.lower < r.ci.upper < 1.0
        @test r.ci.lower ≈ r.estimate - z * r.se atol = 1e-12
        @test r.ci.upper ≈ r.estimate + z * r.se atol = 1e-12
        @test abs((r.ci.lower + r.ci.upper) / 2 - r.estimate) < 1e-12
        @test abs((r.ci.lower + r.ci.upper) / 2 - r.corrected) > 1e-4
    end
    # Extreme level near 1 must still produce a finite critical value (no Inf*0 NaN).
    r_hi = icc(fit; level = prevfloat(1.0))
    @test isfinite(r_hi.ci.lower) && isfinite(r_hi.ci.upper)
end
