using Test
using Random
using LinearAlgebra
using DRModels
using DRModels.StatsModels

@testset "#2221 relmat/animal structured Gaussian LSS and q2 SD routes refuse non-symmetric K/A" begin
    Random.seed!(82)
    G = 10
    m = 6
    n = G * m
    g = repeat(1:G, inner = m)
    x = randn(n)
    A0 = randn(G, G)
    K0 = Matrix(Symmetric(A0 * A0' / G + 0.5I))
    u = cholesky(K0).L * randn(G) * 0.8
    y = 1 .+ 0.5 .* x .+ u[g] .+ exp.(-0.3 .+ 0.3 .* x) .* randn(n)
    Ka = copy(K0)
    Ka[5, 2] += 0.3
    Ka[7, 3] += 0.2

    @testset "relmat(1 | g) with sigma ~ x refuses non-symmetric K matching sigma ~ 1" begin
        f_const = bf(@formula(y ~ x + relmat(1 | g)), @formula(sigma ~ 1))
        f_het = bf(@formula(y ~ x + relmat(1 | g)), @formula(sigma ~ x))
        @test_throws r"not symmetric"i drm(f_const, Gaussian(); data = (y = y, x = x, g = g), K = Ka)
        @test_throws r"not symmetric"i drm(f_het, Gaussian(); data = (y = y, x = x, g = g), K = Ka)

        fit_het = drm(f_het, Gaussian(); data = (y = y, x = x, g = g), K = K0)
        @test fit_het.converged
        @test isfinite(loglik(fit_het))
    end

    @testset "animal(1 | g) with sigma ~ x refuses non-symmetric A" begin
        f_anim = bf(@formula(y ~ x + animal(1 | g)), @formula(sigma ~ x))
        @test_throws r"not symmetric"i drm(f_anim, Gaussian(); data = (y = y, x = x, g = g), A = Ka)
        fit_anim = drm(f_anim, Gaussian(); data = (y = y, x = x, g = g), A = K0)
        @test fit_anim.converged
    end

    @testset "relmat(1 | g) with sd(g, relmat) ~ xg refuses non-symmetric K" begin
        xg_grp = randn(G)
        xg = xg_grp[g]
        f_lss = bf(@formula(y ~ x + relmat(1 | g)), @formula(sigma ~ x), @formula(sd(g, relmat) ~ xg))
        @test_throws r"not symmetric"i drm(f_lss, Gaussian(); data = (y = y, x = x, xg = xg, g = g), K = Ka)
        fit_lss = drm(f_lss, Gaussian(); data = (y = y, x = x, xg = xg, g = g), K = K0)
        @test fit_lss.converged
    end

    @testset "relmat(1 + x | g) q2 SD route refuses non-symmetric K" begin
        f_q2 = bf(
            @formula(y ~ x + relmat(1 + x | g)),
            @formula(sigma ~ 1),
            @formula(sd(g, relmat, coef(intercept)) ~ 1),
            @formula(sd(g, relmat, coef(x)) ~ 1),
        )
        @test_throws r"not symmetric"i drm(f_q2, Gaussian(); data = (y = y, x = x, g = g), K = Ka)
        fit_q2 = drm(f_q2, Gaussian(); data = (y = y, x = x, g = g), K = K0)
        @test isfinite(loglik(fit_q2))
    end
end
