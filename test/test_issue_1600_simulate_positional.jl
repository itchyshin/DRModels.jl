using DRModels, Random, Test

@testset "#1600 simulate positional newdata refuses" begin
    Random.seed!(1600)
    n = 40
    g = repeat(1:4, outer = n ÷ 4)
    x = randn(n)
    y = randn(n)
    data = (; y, x, g)
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = data)
    nd = (; x = randn(5), g = fill(1, 5))
    msg = "simulate(fit; newdata"
    @test_throws ArgumentError simulate(fit, nd)
    try
        simulate(fit, nd)
    catch e
        e isa ArgumentError || rethrow()
        @test occursin(msg, e.msg)
    end
end