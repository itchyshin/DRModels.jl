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
    for kw in ((;), (; nsim = 2))
        err = try
            simulate(fit, nd; kw...)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("simulate(fit; newdata =", err.msg)
    end
    @test size(simulate(fit; newdata = nd, nsim = 2)) == (5, 2)
end
