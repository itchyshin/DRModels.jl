# refs #1624 — R-style `:` interactions fail with ArgumentError, not MethodError
using DRModels, Random, Test

@testset "issue 1624: colon interactions" begin
    rng = MersenneTwister(42)
    n = 80
    x = randn(rng, n)
    g = rand(rng, ["a", "b", "c"], n)
    h = rand(rng, ["L1", "L2"], n)
    y = @. 0.3 + 0.5 * x + randn(rng)
    data_xg = (; y, x, g)
    data_gh = (; y, g, h)
    err_xg = try
        drm(bf(@formula(y ~ x + x:g), @formula(sigma ~ 1)), Gaussian(); data = data_xg)
        nothing
    catch e
        e
    end
    @test err_xg isa ArgumentError
    msg_xg = sprint(showerror, err_xg)
    @test occursin("x:g", msg_xg) || occursin("x & g", msg_xg)
    err_gh = try
        drm(bf(@formula(y ~ g + h + g:h), @formula(sigma ~ 1)), Gaussian(); data = data_gh)
        nothing
    catch e
        e
    end
    @test err_gh isa ArgumentError
    msg_gh = sprint(showerror, err_gh)
    @test occursin("g:h", msg_gh) || occursin("&", msg_gh)
    fit = drm(bf(@formula(y ~ x * g), @formula(sigma ~ 1)), Gaussian(); data = data_xg)
    @test isfinite(loglikelihood(fit))
end