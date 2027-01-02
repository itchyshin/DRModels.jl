module TestW19BChibarLrtBoundaryApiParity

using DRModels, Random, Test
using Distributions: Chisq, ccdf

@testset "Wave 19B boundary API parity" begin
    s = 3.5
    p1 = 0.5 * ccdf(Chisq(1), s)
    p2 = p1 + 0.25 * ccdf(Chisq(2), s)

    @testset "scalar" begin
        @test chibar_pvalue(s) == chibar_pvalue(s, 1) == chibar_pvalue(s; q = 1) == p1
        @test chibar_pvalue(s, 2) == chibar_pvalue(s; q = 2) == p2
        @test chibar_pvalue(-1) == 0.5
        @test chibar_pvalue(-1; q = 2) == 0.75
        @test isnan(chibar_pvalue(NaN))
        @test isnan(chibar_pvalue(NaN, 2))
        @test_throws ArgumentError chibar_pvalue(s, 0)
        @test_throws ArgumentError chibar_pvalue(NaN; q = 3)
    end

    @testset "arrays" begin
        stats = [-1.0, 0.0, s, NaN]
        @test isequal(chibar_pvalue(stats), [0.5, 0.5, p1, NaN])
        @test isequal(chibar_pvalue(stats, 2), [0.75, 0.75, p2, NaN])
        @test isequal(chibar_pvalue(reshape(stats, 2, 2); q = 2), [0.75 p2; 0.75 NaN])
        @test isempty(chibar_pvalue(Float64[]))
        @test isempty(chibar_pvalue(Int[], 2))
        @test_throws ArgumentError chibar_pvalue(Float64[], 3)
        @test_throws ArgumentError chibar_pvalue(Int[]; q = 0)
    end

    @testset "Gaussian random intercept" begin
        rng = Random.Xoshiro(20261226)
        g = repeat(1:12, inner = 6)
        x = randn(rng, length(g))
        y = 0.5 .* x .+ randn(rng, 12)[g] .+ randn(rng, length(g))
        data = (; y, x, g)
        full = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data)
        reduced = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
        result = lrt_boundary(full, reduced; q = 1)
        @test result == lrt_boundary(full, reduced, 1) == lrt_boundary(full, reduced)
        @test keys(result) == (:statistic, :q, :pvalue, :pvalue_naive, :df)
        @test result.df == dof(full) - dof(reduced) == 1
        intercept = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gaussian(); data)
        @test lrt_boundary(full, intercept, 1).df == dof(full) - dof(intercept) == 2
    end

    for f in (chibar_pvalue, lrt_boundary)
        ms = collect(methods(f))
        @test !any(Base.isambiguous(ms[i], ms[j]) for i in eachindex(ms) for j in 1:(i - 1))
    end
end

end
