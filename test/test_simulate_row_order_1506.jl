# simulate(fit; data) with the fitting rows in another order (Q-S3, #1506; decision card 15 Dec, D7).
# The mean comes from the rows of `data`; the per-row scales must come from the same rows.
using DRModels
using Test, Random, Statistics

@testset "simulate(fit; data) puts sigma on the rows of data (#1506)" begin
    rng = MersenneTwister(1506)
    G, m = 40, 10
    n = G * m
    g = repeat(1:G, inner = m)
    x = randn(rng, n)
    z = randn(rng, n)
    b = 0.5 .* randn(rng, G)
    y = 1.0 .+ 0.5 .* x .+ b[g] .+ exp.(-0.2 .+ 0.8 .* z) .* randn(rng, n)
    d = (; y, x, z, g)
    fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ z)), Gaussian(); data = d)
    sig = fit.scales[:sigma]
    @test sig ≈ exp.(coef(fit, :sigma)[1] .+ coef(fit, :sigma)[2] .* z) rtol = 1e-6

    # Fit order: the fit is passed through unchanged, so bootstrap draws are as before.
    @test DRModels._scales_on_data_rows(fit, d) === fit

    # Rows in another order: the per-row sigma follows the rows of `data`.
    perm = randperm(MersenneTwister(7), n)
    dp = map(c -> c[perm], d)
    fp = DRModels._scales_on_data_rows(fit, dp)
    @test fp !== fit
    @test fp.scales[:sigma] ≈ sig[perm] rtol = 1e-8
    @test coef(fp) == coef(fit) && loglikelihood(fp) == loglikelihood(fit)

    # The draws: per-row variance tracks sigma^2 of the row of `dp`, not of the fit row.
    Y = simulate(fit; data = dp, nsim = 3000, rng = MersenneTwister(11))
    @test size(Y) == (n, 3000)
    v = vec(var(Y; dims = 2))
    @test cor(v, sig[perm] .^ 2) > 0.95
    @test abs(cor(v, sig .^ 2)) < 0.3
end

@testset "_scales_on_data_rows keeps stored values that are not a reordering" begin
    rng = MersenneTwister(2)
    n = 60
    x = randn(rng, n)
    g = repeat(1:12, inner = 5)
    y = 0.3 .+ x .+ 0.4 .* randn(rng, 12)[g] .+ 0.7 .* randn(rng, n)
    d = (; y, x, g)
    fit = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data = d)
    # Constant sigma: any order matches row by row, nothing to move.
    @test DRModels._scales_on_data_rows(fit, map(c -> reverse(c), d)) === fit
    # `data` without the columns `predict_parameters` needs: the fit is passed through.
    @test DRModels._scales_on_data_rows(fit, (; g)) === fit
    @test DRModels._scales_on_data_rows(fit, nothing) === fit
end
