using Test, DRModels

# W14D-01-F3: a lambda = 0 ridge row was scored as 0 * beta^2, which is NaN once beta^2
# overflows although beta is finite. It must contribute exactly zero.
@testset "W14D-01-F3: zero-precision ridge prior contributes zero" begin
    names = [:mu => ["(Intercept)"]]; ints = Dict(:mu => 1)
    rows0 = DRModels._resolve_fixed_priors(drm_priors(drm_prior_ridge(; dpar = :mu, coef = "(Intercept)", lambda = 0)), names, ints)
    @test DRModels._fixed_prior_value(rows0, [1e155]) == 0.0
    @test DRModels._fixed_prior_value(rows0, [3.0]) == 0.0
    # a positive ridge and a normal prior are unchanged
    rows1 = DRModels._resolve_fixed_priors(drm_priors(drm_prior_ridge(; dpar = :mu, coef = "(Intercept)", lambda = 2)), names, ints)
    @test DRModels._fixed_prior_value(rows1, [3.0]) == 0.5 * 2 * 9
    rowsn = DRModels._resolve_fixed_priors(drm_priors(drm_prior_normal(; dpar = :mu, coef = "(Intercept)", mean = 1, sd = 2)), names, ints)
    @test DRModels._fixed_prior_value(rowsn, [3.0]) ≈ 0.5 * (3 - 1)^2 / 4 + log(2) + 0.5 * log(2π)
end
