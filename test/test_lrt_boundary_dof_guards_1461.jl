# refs #1461: `lrt_boundary` must refuse swapped models and impossible `q`.
using DRModels
using Test, Random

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
    @test ok.pvalue < 1.0
end