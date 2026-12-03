# test_update_data_only.jl -- one-argument `update(fit; data=...)` refits with stored formula (#1617).
using DRModels, Test, Random

@testset "update(fit; data) reuses stored formula (#1617)" begin
    Random.seed!(202611281617)
    f = bf(@formula(y ~ 1 + x), @formula(sigma ~ 1 + x))
    d1 = (y = randn(80), x = randn(80))
    d2 = (y = randn(80), x = randn(80))
    fit1 = drm(f, Gaussian(); data = d1, control = DRMControl(se = false, seed = 11))
    fresh = drm(f, Gaussian(); data = d2, control = DRMControl(se = false, seed = 11))
    updated = update(fit1; data = d2, control = DRMControl(se = false, seed = 11))
    @test coef(updated) ≈ coef(fresh)
    @test loglik(updated) ≈ loglik(fresh)
    @test update(fit1; data = d2, control = DRMControl(se = false, seed = 11)).theta ≈ fresh.theta
end