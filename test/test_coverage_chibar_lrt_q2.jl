# Live `lrt_boundary(; q = 2)` and extra χ̄² tails in src/chibar.jl.
using DRModels
using Test, Random, Statistics
import Distributions: Chisq, Normal, ccdf

@testset "chibar / lrt_boundary coverage (q = 2)" begin
    @testset "chibar_pvalue q = 2: negative statistic clamp" begin
        @test chibar_pvalue(-1.0, 2) == 0.75
        @test chibar_pvalue(-1.0, 1) == 0.5
    end

    @testset "chibar_pvalue q = 2 is not bounded by the naive chi2(1) tail" begin
        # f(s) = 0.25 P(chi2_2 > s) - 0.5 P(chi2_1 > s) changes sign at s ~ 1.183;
        # above it the q = 2 mixture p-value EXCEEDS ccdf(Chisq(1), s).
        @test chibar_pvalue(1.0, 2) < ccdf(Chisq(1), 1.0)
        @test chibar_pvalue(2.4, 2) > ccdf(Chisq(1), 2.4)
    end

    @testset "lrt_boundary with two nested random intercepts (q = 2)" begin
        Random.seed!(202611201)
        G = 40; m = 10; n = G * m
        g = repeat(1:G, inner = m)
        h = repeat(1:4, inner = n ÷ 4)
        x = randn(n)
        y = 0.2 .- 0.3 .* x .+ 0.4 .* randn(n) .+
            0.0 .* (randn(G)[g] .+ randn(4)[h])  # true null for both RE
        data = (; y, x, g, h)

        full = drm(bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1)),
                    Gaussian(); data = data)
        reduced = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = data)

        t = lrt_boundary(full, reduced; q = 2)
        @test t.q == 2
        @test t.statistic ≈ 2 * (loglik(full) - loglik(reduced))
        @test t.pvalue == chibar_pvalue(t.statistic, 2)
        @test t.pvalue_naive == ccdf(Chisq(2), max(t.statistic, 0.0))
        @test t.pvalue <= t.pvalue_naive
        # Independent closed form: P(chi2_1 > s) = 2 P(Z > sqrt(s)), P(chi2_2 > s) = exp(-s/2).
        s = max(t.statistic, 0.0)
        @test t.pvalue ≈ 0.5 * 2 * ccdf(Normal(), sqrt(s)) + 0.25 * exp(-s / 2) atol = 1e-14
        @test t.pvalue >= chibar_pvalue(t.statistic, 1)
    end
end