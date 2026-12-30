using DRModels
using Test, Random, Statistics

# #2170: hurdle Poisson, `TruncatedPoisson()` + `hu`. Reference values are drmTMB's
# `truncated_poisson()` + `hu` on the same data (from the issue).
@testset "hurdle Poisson (#2170)" begin
    n = 200
    gi = [mod(i, 10) + 1 for i in 1:n]
    x = [sin(i) for i in 1:n]
    y = [mod(i, 4) == 0 ? 0 : floor(Int, exp(0.8 + 0.5x[i] + 0.6sin(3gi[i]))) + mod(i, 3) for i in 1:n]
    fit = drm(bf(@formula(y ~ x), @formula(hu ~ x)), TruncatedPoisson(); data = (; y, x))
    @test is_converged(fit)
    @test loglik(fit) ≈ -351.537121 atol = 1e-5
    @test coef(fit, :mu) ≈ [0.85294, 0.47237] atol = 2e-5
    @test coef(fit, :hu) ≈ [-0.99943, -0.20477] atol = 2e-5
    # E[Y] = (1 - hu) lambda / (1 - exp(-lambda))
    λ = exp.(coef(fit, :mu)[1] .+ coef(fit, :mu)[2] .* x)
    π = 1 ./ (1 .+ exp.(-(coef(fit, :hu)[1] .+ coef(fit, :hu)[2] .* x)))
    ey = (1 .- π) .* λ ./ (-expm1.(-λ))
    @test fitted(fit) ≈ ey
    @test predict_parameters(fit, (; x))[:hu] ≈ π
    sims = simulate(fit; nsim = 400, rng = MersenneTwister(1))
    M = sims isa AbstractMatrix ? sims : reduce(hcat, sims)
    @test mean(M .== 0) ≈ mean(π) atol = 0.01
    @test mean(M) ≈ mean(ey) atol = 0.03
    r = residuals(fit; type = :quantile, rng = MersenneTwister(2))
    @test all(isfinite, r)
    @test abs(mean(r)) < 0.3
    # without `hu`, zeros are still refused
    @test_throws ErrorException drm(bf(@formula(y ~ x)), TruncatedPoisson(); data = (; y, x))
end
