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
    # The stored estimator options are reused, as with the formula form.
    dre = (; d2..., g = repeat(1:10, inner = 8))
    reml = drm(bf(@formula(y ~ 1 + x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = dre, method = :REML)
    @test update(reml; data = dre).estim_method === :REML
    # New factor levels in the new data are read afresh, not from the first fit.
    ff = bf(@formula(y ~ 1 + f), @formula(sigma ~ 1))
    two = (; d1..., f = repeat(["a", "b"], 40))
    three = (; d2..., f = repeat(["a", "b", "c", "d"], 20))
    @test coef(update(drm(ff, Gaussian(); data = two); data = three)) ≈ coef(drm(ff, Gaussian(); data = three))
    @test_throws Exception update(fit1)
end
