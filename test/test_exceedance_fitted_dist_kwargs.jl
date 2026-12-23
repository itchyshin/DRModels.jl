using Test
using DRModels
using Random

@testset "exceedance and fitted_distribution keyword forwarding" begin
    rng = Random.Xoshiro(1378)
    x = repeat([-1.5, -0.5, 0.5, 1.5], 8)
    g = repeat(string.(1:8), inner=4)
    y = 0.8 .+ 0.6 .* x .+ repeat(0.5 .* randn(rng, 8), inner=4) .+
        0.3 .* randn(rng, length(x))
    data = (; y, x, g)
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
    nd = (; x = [-1.0, 0.0, 1.0])

    @testset "exceedance positional and keyword forms" begin
        fitted_upper = exceedance(fit, 1.0, nothing, false, nothing)
        @test length(fitted_upper) == length(y)
        @test exceedance(fit, 1.0) == fitted_upper
        @test exceedance(fit; threshold=1.0) == fitted_upper
        @test exceedance(fit; threshold=1.0, newdata=nothing, lower_tail=false,
                         response=nothing) == fitted_upper
        @test !exceedance(fit; threshold=1.0).calibrated

        upper = exceedance(fit, 1.0, nd, false, nothing)
        lower = exceedance(fit, 1.0, nd, true, nothing)
        @test length(upper) == length(nd.x)
        @test exceedance(fit, 1.0, nd) == upper
        @test exceedance(fit, 1.0, nd, true) == lower
        @test exceedance(fit, 1.0; newdata=nd) == upper
        @test exceedance(fit, 1.0; lower_tail=true, newdata=nd) == lower
        @test exceedance(fit, 1.0; newdata=nd, lower_tail=true, response=nothing) == lower
        @test exceedance(fit; threshold=1.0, newdata=nd) == upper
        @test exceedance(fit; threshold=1.0, newdata=nd, lower_tail=true,
                         response=nothing) == lower
        @test upper .+ lower ≈ ones(length(nd.x))
        @test exceedance(fit, 1.0; lower_tail=true) .+ fitted_upper ≈ ones(length(y))
    end

    @testset "fitted_distribution positional and keyword forms" begin
        fitted = fitted_distribution(fit)
        fitted_pos = fitted_distribution(fit, nothing, nothing)
        fitted_kw = fitted_distribution(fit; newdata=nothing, response=nothing)
        @test fitted.params == fitted_pos.params == fitted_kw.params
        @test length(fitted.params.mu) == length(y)
        @test fitted.d(y) == fitted_pos.d(y) == fitted_kw.d(y)
        @test fitted.p(y) == fitted_pos.p(y) == fitted_kw.p(y)
        probs = fill(0.75, length(y))
        @test fitted.q(probs) == fitted_pos.q(probs) == fitted_kw.q(probs)

        pos = fitted_distribution(fit, nd, nothing)
        short = fitted_distribution(fit, nd)
        kw = fitted_distribution(fit; newdata=nd)
        full_kw = fitted_distribution(fit; newdata=nd, response=nothing)
        @test length(pos.params.mu) == length(nd.x)
        values = fill(1.0, length(nd.x))
        probs_nd = [0.1, 0.5, 0.9]
        for fd in (short, kw, full_kw)
            @test fd.params == pos.params
            @test fd.d(values) == pos.d(values)
            @test fd.p(values) == pos.p(values)
            @test fd.p(values; lower_tail=false) == pos.p(values; lower_tail=false)
            @test fd.q(probs_nd) == pos.q(probs_nd)
            @test fd.p(fd.q(probs_nd)) ≈ probs_nd
        end
        @test kw.p(values) ≈ exceedance(fit; threshold=1.0, newdata=nd, lower_tail=true)
        @test kw.p(values; lower_tail=false) ≈ exceedance(fit, 1.0; newdata=nd)
    end

    @testset "univariate response refusals" begin
        @test_throws ArgumentError exceedance(fit, 1.0, nd, false, 1)
        @test_throws ArgumentError exceedance(fit, 1.0; response=1)
        @test_throws ArgumentError exceedance(fit; threshold=1.0, newdata=nd, response=1)
        @test_throws ArgumentError fitted_distribution(fit, nd, 1)
        @test_throws ArgumentError fitted_distribution(fit; response=1)
        @test_throws ArgumentError fitted_distribution(fit; newdata=nd, response=1)
    end

    @testset "random-effect fit refusals" begin
        re_fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)),
                     Gaussian(); data)
        @test_throws ArgumentError exceedance(re_fit, 1.0)
        @test_throws ArgumentError exceedance(re_fit; threshold=1.0)
        @test_throws ArgumentError exceedance(re_fit, 1.0; newdata=nd, lower_tail=true)
        @test_throws ArgumentError fitted_distribution(re_fit)
        @test_throws ArgumentError fitted_distribution(re_fit, nd)
        @test_throws ArgumentError fitted_distribution(re_fit; newdata=nd)
    end
end
