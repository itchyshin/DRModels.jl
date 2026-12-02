# Prior weights are not frequency weights (drmTMB #1863). nobs counts every
# row, including zero-weight rows. bic uses the count of rows with weight > 0.
using Test
using DRModels, Random

@testset "prior weights: nobs row count and BIC vs row replication (drmTMB #1863)" begin
    Random.seed!(2)
    d = (; y = randn(30), x = randn(30))
    f = bf(@formula(y ~ x), @formula(sigma ~ 1))
    ctrl = DRMControl(se = false)
    f_unit = drm(f, Gaussian(); data = d, control = ctrl)
    f_w = drm(f, Gaussian(); data = d, weights = fill(2.0, 30), control = ctrl)
    idx = repeat(1:30, inner = 2)
    d_rep = (; y = d.y[idx], x = d.x[idx])
    f_rep = drm(f, Gaussian(); data = d_rep, control = ctrl)

    @test nobs(f_unit) == 30
    @test nobs(f_w) == 30
    @test nobs(f_rep) == 60
    @test loglik(f_w) ≈ loglik(f_rep) atol = 1e-10
    @test aic(f_w) ≈ aic(f_rep) atol = 1e-10
    @test bic(f_w) != bic(f_rep)
    @test bic(f_w) < bic(f_rep)  # fewer positive-weight rows => smaller log(n) penalty
end

@testset "prior weights: nobs keeps zero-weight rows; bic drops them (drmTMB #1878)" begin
    Random.seed!(931931)
    n = 24
    k = 5
    d = (; y = randn(n), x = randn(n))
    w = fill(1.0, n)
    w[1:k] .= 0.0
    f = bf(@formula(y ~ x), @formula(sigma ~ 1))
    ctrl = DRMControl(se = false)
    fit = drm(f, Gaussian(); data = d, weights = w, control = ctrl)
    @test nobs(fit) == n
    @test bic(fit) ≈ -2 * loglik(fit) + dof(fit) * log(n - k) atol = 1e-12
    kpar = dof(fit)
    @test aicc(fit) ≈ aic(fit) + 2 * kpar * (kpar + 1) / (n - kpar - 1) atol = 1e-12
end
