using DRModels
using Test, Logging, StableRNGs
import Distributions

# #959: the NB2 `sigma ~ 1 + (1 | g)` SD-regression route clamps -2 log sigma to [-8, 8]
# in its objective and in its conditional modes. A fit that ends there must say so.
function _nb2_clamp_warnings(data)
    f = bf(@formula(y ~ 1), @formula(sigma ~ 1 + (1 | g)), @formula(sd(g, sigma) ~ 1))
    logger = Test.TestLogger(min_level = Logging.Warn)
    fit = Logging.with_logger(() -> drm(f, NegBinomial2(); data, se = false), logger)
    return fit, [r.message for r in logger.logs if occursin("ended at a clamp", r.message)]
end

@testset "NB2 sigma-SD route warns at the log sigma clamp (#959)" begin
    g = repeat(1:12, inner = 12)

    # Counts with less spread than a Poisson: the NB2 size runs to its cap exp(8).
    under = Float64.(4 .+ mod.(1:length(g), 3))
    fit, msgs = _nb2_clamp_warnings((; y = under, g))
    @test only(coef(fit, :sigma)) <= -4 + 1e-3
    @test length(msgs) == 1
    @test occursin("NB2 sigma SD regression", only(msgs))
    @test occursin("log sigma (fixed part) at its lower clamp -4", only(msgs))
    @test occursin("conditional log sigma (with the group modes) at its lower clamp -4", only(msgs))

    # Overdispersed counts end inside the clamp: no warning.
    rng = StableRNG(959)
    over = Float64[rand(rng, Distributions.NegativeBinomial(2.0, 2.0 / 7.0)) for _ in g]
    fit, msgs = _nb2_clamp_warnings((; y = over, g))
    @test all(s -> exp(-4) < s < exp(4), sigma(fit))
    @test isempty(msgs)

    # Quiet inside bootstrap and profile refits.
    quiet = DRModels._without_boundary_warnings(() -> last(_nb2_clamp_warnings((; y = under, g))))
    @test isempty(quiet)
end
