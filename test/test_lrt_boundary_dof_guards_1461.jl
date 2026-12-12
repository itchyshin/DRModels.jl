# refs #1461: `lrt_boundary` must refuse swapped models and impossible `q`.
using DRModels
using Test, Random
using Distributions: Chisq, ccdf

function _argmsg1461(f)
    try
        f()
        ""
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end
end

@testset "lrt_boundary dof and q guards (#1461)" begin
    Random.seed!(1461)
    n = 30
    g = fill("a", n)
    y = randn(n)
    data = (; y, g)
    full = drm(bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data)
    reduced = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gaussian(); data)
    Δdof = dof(full) - dof(reduced)
    @test Δdof > 0

    swapped = _argmsg1461(() -> lrt_boundary(reduced, full; q = 1))
    @test occursin("lrt_boundary", swapped)
    @test occursin("more parameters", swapped)

    badq = _argmsg1461(() -> lrt_boundary(full, reduced; q = Δdof + 1))
    @test occursin("lrt_boundary", badq)
    @test occursin("q", badq)

    ok = lrt_boundary(full, reduced; q = 1)
    # This pair differs only by the one boundary variance, so r = 0.
    @test Δdof == 1
    @test ok.q == 1
    @test ok.pvalue == chibar_pvalue(ok.statistic, 1)
    @test ok.pvalue_naive == ccdf(Chisq(Δdof), max(ok.statistic, 0.0))
    @test ok.pvalue < 1.0
end

@testset "lrt_boundary shifts chi-bar when q < Δdof" begin
    # One interior restriction (x) plus one boundary variance. The guard accepts
    # q = 1, but the null is 0.5·χ²(1) + 0.5·χ²(2), not the r = 0 mixture, and
    # the naive reference is χ²(Δdof), not χ²(q). The r = 0 p-values are smaller.
    Random.seed!(1643)
    n = 40
    g = repeat(["a", "b", "c", "d"], inner = 10)
    x = randn(n)
    y = 0.2 .+ 0.3 .* x .+ randn(n)
    data = (; y, x, g)
    full = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data)
    reduced = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gaussian(); data)
    Δdof = dof(full) - dof(reduced)
    @test Δdof == 2

    t = lrt_boundary(full, reduced; q = 1)
    r = Δdof - t.q
    @test r == 1
    s = max(t.statistic, 0.0)
    expected = 0.5 * ccdf(Chisq(r), s) + 0.5 * ccdf(Chisq(r + 1), s)
    @test s > 0
    @test expected > chibar_pvalue(t.statistic, 1)
    @test t.pvalue == expected
    @test t.pvalue_naive == ccdf(Chisq(Δdof), s)
    @test t.pvalue <= t.pvalue_naive
    @test t.q == 1
end

@testset "shifted chi-bar weights for q = 2 and the r = 0 atom" begin
    # q = 2 keeps the independent 0.25/0.5/0.25 weights on χ²(r+k).
    s = 3.0
    expected2 = 0.25 * ccdf(Chisq(1), s) + 0.5 * ccdf(Chisq(2), s) + 0.25 * ccdf(Chisq(3), s)
    @test DRModels._chibar_shifted_pvalue(s, 2, 1) == expected2
    @test expected2 > chibar_pvalue(s, 2)
    # r = 0 is exactly chibar_pvalue, including the atom at a non-positive statistic.
    @test DRModels._chibar_shifted_pvalue(4.0, 1, 0) == chibar_pvalue(4.0, 1)
    @test DRModels._chibar_shifted_pvalue(4.0, 2, 0) == chibar_pvalue(4.0, 2)
    @test DRModels._chibar_shifted_pvalue(-2.0, 1, 0) == 0.5
    # r > 0 has no atom: a non-positive statistic has upper-tail probability 1.
    @test DRModels._chibar_shifted_pvalue(-2.0, 1, 1) == 1.0
    @test DRModels._chibar_shifted_pvalue(0.0, 2, 1) == 1.0
end