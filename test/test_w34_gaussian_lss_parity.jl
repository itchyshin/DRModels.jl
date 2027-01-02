using Test
using DRModels

@testset "Gaussian sd(id) requires independent columns across observed groups" begin
    id = repeat(1:8, inner = 4)
    z = repeat([0.0, 1.0], inner = 16)
    y = [-1.2, -0.4, 0.3, 1.3, -2.1, -0.6, 0.8, 1.9][id] .+
        repeat([-0.3, 0.2, -0.1, 0.2], 8)
    data = (; y, id, z, twice = 2 .* z)
    for method in (:ML, :REML)
        f = bf(@formula(y ~ 1 + (1 | id)), @formula(sigma ~ 1),
               @formula(sd(id) ~ z + twice))
        @test_throws "rank deficient" drm(f, Gaussian(); data, method, control = DRMControl(se = false))
    end

    # Four distinct columns, but only three groups contribute responses.
    x = Float64.(id)
    sparse_data = (; y = ifelse.(id .<= 3, y, NaN), id, x, x2 = x.^2, x3 = x.^3)
    wide = bf(@formula(y ~ 1 + (1 | id)), @formula(sigma ~ 1),
              @formula(sd(id) ~ x + x2 + x3))
    @test_throws "more columns than groups" drm(wide, Gaussian(); data = sparse_data, control = DRMControl(se = false))

    # Many groups can share a predictor value without aliasing the intercept.
    valid = bf(@formula(y ~ 1 + (1 | id)), @formula(sigma ~ 1), @formula(sd(id) ~ z))
    fit = drm(valid, Gaussian(); data, control = DRMControl(se = false))
    @test isfinite(fit.loglik)
    @test length(coef(fit, :sd)) == 2
end
