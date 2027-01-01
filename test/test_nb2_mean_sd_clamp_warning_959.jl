using DRModels
using Test, Logging, StableRNGs, LinearAlgebra
import Distributions

# #959: the NegBinomial2 `sd(...)` routes with random effects on the mean clamp the size to
# [exp(-8), exp(8)], so past log sigma = -4 the likelihood is flat. Counts without
# overdispersion can end there with `converged = true`: the fit must say so, once. The same
# holds at the upper limit of 4.
@testset "NB2 sd(...) routes on the mean warn at the size clamp (#959)" begin
    G, m = 20, 10
    n = G * m
    g = repeat(1:G, inner = m)
    A = Matrix(1.0I, G, G)
    # One random effect (`slope = false`) or an intercept and a slope.
    function simulate_counts(seed, slope, draw)
        rng = StableRNG(seed)
        x = randn(rng, n)
        z0, z1 = randn(rng, G)[g], randn(rng, G)[g]
        u, v = 0.4 .* randn(rng, G), 0.25 .* randn(rng, G)
        eta1 = 1 .+ 0.3 .* x .+ u[g]
        y1 = [draw(rng, exp(e)) for e in eta1]   # drawn in both cases, so the stream is the same
        y = slope ? [draw(rng, exp(e)) for e in eta1 .+ x .* v[g]] : y1
        return (; y, x, z0, z1, g = string.(g))
    end
    pois(rng, mu) = rand(rng, Distributions.Poisson(mu))
    nb(rng, mu) = rand(rng, Distributions.NegativeBinomial(2, 2 / (2 + mu)))

    function clamp_messages(f, data; kw...)
        logger = Test.TestLogger(min_level = Logging.Warn)
        fit = with_logger(() -> drm(f, NegBinomial2(); data, g_tol = 1e-5, kw...), logger)
        msgs = [String(r.message) for r in logger.logs]
        return fit, filter(s -> occursin("clamp at log sigma", s) || occursin("ended at a clamp", s), msgs)
    end

    routes = (
        ("two mean effects", 2, true, (;),
         bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sigma ~ 1),
            @formula(sd(g, coef(intercept)) ~ z0), @formula(sd(g, coef(x)) ~ z1))),
        ("animal intercept", 3, false, (; A),
         bf(@formula(y ~ x + animal(1 | g)), @formula(sigma ~ 1), @formula(sd(g, animal) ~ z0))),
        ("animal intercept and slope", 2, true, (; A),
         bf(@formula(y ~ x + animal(1 + x | g)), @formula(sigma ~ 1),
            @formula(sd(g, animal, coef(intercept)) ~ z0), @formula(sd(g, animal, coef(x)) ~ z1))))
    @testset "$label" for (label, seed, slope, kw, f) in routes
        data = simulate_counts(seed, slope, pois)
        for se in (true, false)
            fit, msgs = clamp_messages(f, data; se, kw...)
            @test only(coef(fit, :sigma)) <= -4 + 1e-3
            @test length(msgs) == 1
            @test occursin("caps the size at exp(8.0) through a clamp at log sigma = -4.0", only(msgs))
        end
        # Quiet inside bootstrap and profile refits.
        quiet = DRModels._without_boundary_warnings(() -> last(clamp_messages(f, data; se = false, kw...)))
        @test isempty(quiet)
        # Three large counts and zeros elsewhere: past the upper limit of 4.
        y = zeros(Int, n)
        y[[7, 95, 191]] .= 100
        fit, msgs = clamp_messages(f, merge(data, (; y)); se = false, kw...)
        @test only(coef(fit, :sigma)) >= 4 - 1e-3
        @test length(msgs) == 1
        @test occursin("dispersion log sigma at its upper clamp 4.0", only(msgs))
        # Overdispersed counts: inside the clamp, no message.
        fit, msgs = clamp_messages(f, simulate_counts(1, slope, nb); se = true, kw...)
        @test abs(only(coef(fit, :sigma))) < 3.9
        @test isempty(msgs)
    end
end
