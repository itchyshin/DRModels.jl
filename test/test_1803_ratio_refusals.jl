# #1803: icc, repeatability and heritability refuse fits without a single Gaussian residual
# variance (another family, `sigma ~ 0 + x`, a random slope on sigma), as drmTMB does.

module Test1803RatioRefusals

using DRModels
using Test, StableRNGs, LinearAlgebra
import Distributions

const RATIOS = (icc, repeatability, heritability)

@testset "variance ratios need one Gaussian residual variance" begin
    rng = StableRNG(1803)
    G = 20; m = 10; n = G * m
    g = repeat(1:G, inner = m)
    x = Float64.(repeat([0, 1], n ÷ 2))
    b = randn(rng, G)
    y = 0.5 .+ b[g] .+ 2.0 .^ x .* randn(rng, n)
    fit(sigma_form) = drm(bf(@formula(y ~ 1 + (1 | g)), sigma_form), Gaussian(); data = (; y, x, g))

    slope_only = fit(@formula(sigma ~ 0 + x))
    ok = fit(@formula(sigma ~ 1))
    counts = Float64[rand(rng, Distributions.NegativeBinomial(3.0, 3.0 / (3.0 + exp(1 + 0.5b[k])))) for k in g]
    nb2 = drm(bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1)), NegBinomial2(); data = (; y = counts, g))
    lss = drm(bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ 1)),
              NegBinomial2(); data = (; y = counts, g))

    # A mean random intercept next to a random slope on sigma: `drm` does not fit this
    # layout at present, so the refusal is checked on a constructed fit.
    f = bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1 + (0 + x | g)))
    sigma_slope = DRModels._withformula(DRModels.DrmFit(Gaussian(), [:mu => 1:1, :sigma => 2:2, :resd => 3:4],
        [:mu => ["(Intercept)"], :sigma => ["(Intercept)"], :resd => ["g", "g_x_logsigma"]],
        [0.0, 0.0, 0.0, log(0.5)], Matrix(1.0I, 4, 4), -10.0, n, true,
        Dict(:mu => zeros(n)), Dict(:mu => y), Dict(:sigma => ones(n))), f)

    for ratio in RATIOS
        @test 0 < ratio(ok).estimate < 1
        @test_throws "not an intercept" ratio(slope_only)
        @test_throws "need a Gaussian fit" ratio(nb2)
        @test_throws "random slope on `sigma`" ratio(sigma_slope)
    end
    @test_throws "need a Gaussian fit" repeatability(lss, (; x = [0.0]))
end

end # module
