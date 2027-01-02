# A random-effect term written twice on one grouping enters the same variance twice, so only the sum of
# the two is determined. Check the source for exact repeats and the parsed terms for equivalent ones.
using DRModels, Test, Random
import StatsModels

@testset "prior previews check random terms before StatsModels merges them" begin
    data = (y = 1:6, x = [0, 1, 0, 1, 0, 1], g = ["a", "a", "b", "b", "c", "c"])
    priors = drm_priors(drm_prior_sd_gamma(group = "g", shape = 2.0, rate = 3.0))
    preview(mu) = drm_resolve_priors(bf(mu, DRModels.@formula(sigma ~ 1)); data, priors)
    single = preview(DRModels.@formula(y ~ x + (1 | g)))
    @test preview(DRModels.@formula(y ~ x + x + (1 | g))) == single
    @test_throws "repeated random-effect term" preview(DRModels.@formula(y ~ x + (1 | g) + (1 | g)))
    @test_throws ArgumentError DRModels.@formula(sigma ~ (0 + x | g) + (x + (0 + x | g)) - 1)
    @test_throws ArgumentError DRModels.@formula(y ~ (1 | p | g) + (1 | p | g))
    @test_throws ArgumentError DRModels.@formula(y ~ phylo(1 | g) + phylo(1 | g))

    # Check whole terms only, and preserve the caller's functions in the delegated formula.
    transform_x = abs
    mixed = DRModels.@formula(y ~ transform_x(x) + (1 | g) + phylo(1 | g))
    @test Set(t.f for t in mixed.rhs) == Set((transform_x, |, phylo))
end

@testset "a repeated random-effect term is refused" begin
    rng = MersenneTwister(4); G = 12; m = 6; n = G * m
    g = repeat(1:G, inner = m); h = repeat(1:m, outer = G); x = randn(rng, n); w = randn(rng, n)
    eta = 0.3 .* x .+ 0.6 .* randn(rng, G)[g] .+ 0.4 .* randn(rng, G)[g] .* x
    base = (; x, w, g = string.("g", g), h = string.("h", h))
    y = eta .+ 0.5 .* randn(rng, n); cnt = Float64.(round.(Int, exp.(clamp.(eta .+ 1, -2, 3))))
    cases = [(Gaussian(), y), (Student(), y), (LogNormal(), exp.(y)), (Gamma(), exp.(y)),
             (Beta(), 1 ./ (1 .+ exp.(-y))), (NegBinomial2(), cnt), (Poisson(), cnt)]
    refused(f, fam, resp) = try
        drm(f, fam; data = merge(base, (; y = resp))); "no error"
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
    for (fam, resp) in cases
        msg = refused(bf(@formula(y ~ x + (0 + x | g) + (x + 0 | g))), fam, resp)
        @test occursin("repeated random-effect term", msg) && occursin("`g`", msg)
    end
    gauss(f...) = refused(bf(f...), Gaussian(), y)
    @test occursin("repeated random-effect term", gauss(@formula(y ~ x + (1 | p | g) + (1 | g))))
    @test occursin("repeated random-effect term", gauss(@formula(y ~ x + (1 + x | g) + (x + 1 | g))))
    @test occursin("repeated random-effect term", gauss(@formula(y ~ x), @formula(sigma ~ 1 + (0 + x | g) + (x + 0 | g))))
    byhand = let f = @formula(y ~ x + (1 | g)); StatsModels.FormulaTerm(f.lhs, (f.rhs..., f.rhs[end])); end
    @test occursin("repeated random-effect term", gauss(byhand))

    # Terms that differ in the coefficient or in the grouping are not repeats.
    for f in (@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(y ~ x + (1 | g) + (1 | h)),
              @formula(y ~ x + (0 + x | g) + (0 + w | g)), @formula(y ~ x + (0 + x | g) + (0 + x | h)))
        @test gauss(f) == "no error"
    end
    # A formula built directly by StatsModels has already lost the duplicate.
    @test length(StatsModels.@formula(y ~ x + (1 | g) + (1 | g)).rhs) == 2

    # The R bridge has the formula text, so it refuses the exact repeat as well.
    K = [0.4^abs(i - j) for i in 1:G, j in 1:G]
    function bridge(mu; sigma = "sigma ~ 1", kw...)
        try
            DRModels.drm_bridge(; formula = (; mu, sigma), family = "gaussian", data = merge(base, (; y)), kw...)
            "no error"
        catch e
            e isa ArgumentError ? e.msg : rethrow()
        end
    end
    for rhs in ("(1 | g) + (1 | g)", "(1 | g) + w + (1|g)", "(0 + x | g) + (0 + x | g)",
                "(1 + x | g) + (1 + x | g)", "(1 | g) + (1 | g) - 1")
        @test occursin("repeated random-effect term", bridge("y ~ x + $rhs"))
    end
    @test occursin("repeated random-effect term", bridge("y ~ x + relmat(1 | g) + relmat(1 | g)"; K))
    @test occursin("repeated random-effect term", bridge("y ~ x"; sigma = "sigma ~ 1 + (1 | g) + (1 | g)"))
    @test bridge("y ~ x + x + (1 | g) + (1 | h)") == "no error"       # a repeated FIXED term is harmless
    @test bridge("y ~ x + (1 | g) + (0 + x | g)") == "no error"
end
