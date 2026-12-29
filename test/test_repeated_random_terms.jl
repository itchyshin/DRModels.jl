# A random-effect term written twice on one grouping enters the same variance twice, so only the sum of
# the two is determined. It is refused, as in drmTMB. StatsModels' `@formula` merges an EXACT repeat
# before `drm()` sees it; a repeat that is spelled differently, labelled, or built by hand gets through.
using DRModels, Test, Random
import StatsModels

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
    # Known limit: the exact repeat is one term by the time `drm()` receives it.
    @test length(@formula(y ~ x + (1 | g) + (1 | g)).rhs) == 2
end
