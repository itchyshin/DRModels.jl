# refs #1626 — refuse empty sigma design instead of BoundsError
using DRModels, Random, Test

@testset "issue 1626: sigma ~ 0" begin
    Random.seed!(77)
    data = (; y = randn(80))
    err = try
        drm(bf(@formula(y ~ 1), @formula(sigma ~ 0)), Gaussian(); data = data)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("sigma ~ 0", msg)
    @test occursin("sigma ~ 1", msg)
end