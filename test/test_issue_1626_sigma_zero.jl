# refs #1626 — a Gaussian `sigma ~ 0` is refused on every route instead of crashing or
# silently fitting with sigma fixed at 1
using DRModels, LinearAlgebra, Random, Test

@testset "issue 1626: sigma ~ 0" begin
    rng = MersenneTwister(77)
    n = 80
    x = randn(rng, n)
    data = (; y = randn(rng, n), x, g = repeat(1:10, inner = 8), h = repeat(1:8, 10),
            v = fill(0.1, n), z = repeat(randn(rng, 10), inner = 8))
    message(f; kw...) = try
        drm(f, Gaussian(); data, kw...)
        "fitted"
    catch e
        e isa ArgumentError ? sprint(showerror, e) : string(typeof(e))
    end
    refused(f; kw...) = (m = message(f; kw...); occursin("sigma ~ 0", m) && occursin("sigma ~ 1", m))
    s0 = @formula(sigma ~ 0)

    @test refused(bf(@formula(y ~ 1), s0))                          # was a BoundsError
    @test refused(bf(@formula(y ~ x + (1 | g)), s0))
    @test refused(bf(@formula(y ~ x + (1 | g)), s0); method = :REML)
    @test refused(bf(@formula(y ~ x + (1 | g) + (1 | h)), s0))
    @test refused(bf(@formula(y ~ x + (1 + x | g)), s0))
    @test refused(bf(@formula(y ~ x + meta_V(v)), s0))
    @test refused(bf(@formula(y ~ x + (1 | g) + meta_V(v)), s0))
    @test refused(bf(@formula(y ~ x), @formula(sigma ~ 0 + (1 | g))))
    @test refused(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 0 + (1 | g))))
    @test refused(bf(@formula(y ~ x + (1 | g)), s0, @formula(sd(g) ~ z)))
    @test refused(bf(@formula(y ~ x + relmat(1 | g)), s0); K = Matrix(1.0I, 10, 10))

    # `sigma ~ 0 + x` has a predictor and still fits.
    @test message(bf(@formula(y ~ 1), @formula(sigma ~ 0 + x))) == "fitted"
end
