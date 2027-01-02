using DRModels, Test

@testset "ZeroOneBeta requires an observed interior response" begin
    fixed = bf(@formula(y ~ 1))
    y = repeat([0.0, 1.0], 8)
    for response in (y, vcat(y, missing))
        @test_throws "at least one interior response" drm(
            fixed, ZeroOneBeta(); data = (y = response,), se = false)
    end

    g = repeat(1:4, inner = 4)
    z = Float64.(g)
    varying_sd = bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1),
                    @formula(zoi ~ 1), @formula(coi ~ 1),
                    @formula(sd(g, coef(intercept)) ~ z))
    @test_throws "at least one interior response" drm(
        varying_sd, ZeroOneBeta(); data = (; y, g, z), se = false)
end
