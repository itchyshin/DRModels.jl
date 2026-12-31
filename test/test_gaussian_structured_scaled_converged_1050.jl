# DRModels.jl#1050 (cluster B): the structured Gaussian fitters and the
# random-intercept routes of gaussian_ranef.jl read `converged` from the unit-free
# Newton-step flag (PR #1044), not `Optim.g_converged` (absolute 1e-8). The same
# stationary fit with a predictor rescaled by 1e4 must read converged, and a
# bootstrap of it must not drop a replicate.
using DRModels
using Test
using Random
using LinearAlgebra

@testset "#1050 cluster B: scaled predictor stays converged" begin
    rng = MersenneTwister(7)
    G = 40; m = 6; n = G * m
    id = repeat(1:G, inner = m)
    x0 = randn(rng, n)
    A = let M = randn(rng, G, G); M * M' / G + I end
    d = sqrt.(diag(A)); K = A ./ (d * d')
    u = 0.8 .* (cholesky(Symmetric(K)).L * randn(rng, G))
    b = 0.4 .* randn(rng, G)
    h = repeat(1:8, outer = n ÷ 8)
    # A real h-level effect keeps the second random-effect variance interior; without
    # it the h variance collapses to the boundary and `converged` is correctly false.
    c = 0.8 .* randn(rng, 8)
    y = 0.3 .+ 0.5 .* x0 .+ u[id] .+ b[id] .+ c[h] .+ exp.(-0.3 .+ 0.1 .* x0) .* randn(rng, n)

    for sc in (1.0, 1e4)
        data = (; y, x = x0 .* sc, id, g = id, h)

        # gaussian_structured.jl: structured intercept, varying scale (`sigma ~ x` goes to
        # `_fit_structured_gaussian_lss`).
        f1 = drm(bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ x)), Gaussian();
                 data, K = K)
        @test is_converged(f1)

        # structured + ordinary bar: failed at scale 1e4 before the switch.
        f2 = drm(bf(@formula(y ~ x + relmat(1 | id) + (1 | g)), @formula(sigma ~ x)),
                 Gaussian(); data = (; y, x = x0 .* sc, id, g = h), K = K)
        @test is_converged(f2)

        # gaussian_ranef.jl: random intercept on the log-sigma axis.
        f3 = drm(bf(@formula(y ~ x), @formula(sigma ~ x + (1 | g))), Gaussian(); data)
        @test is_converged(f3)

        # gaussian_ranef.jl: two ordinary random intercepts.
        f4 = drm(bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ x)), Gaussian();
                 data)
        @test is_converged(f4)
    end

    # The scaled-predictor replicate must keep every bootstrap draw.
    form = bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ x))
    dat = (; y, x = x0 .* 1e4, id)
    res = bootstrap_result(form, Gaussian(); data = dat, K = K, B = 10,
                           rng = MersenneTwister(1050))
    @test res.failed == 0
    @test res.used == 10
    @test res.status == "bootstrap"
end

# `sigma ~ 1` is the case that reaches `_fit_structured_gaussian`. At x * 1e7 the
# same stationary fit misses the absolute 1e-8 gradient bar.
@testset "#1050 cluster B: relmat with constant sigma, scaled predictor" begin
    form = bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1))
    for seed in 1:3
        rng = MersenneTwister(seed)
        G = 40; m = 6; n = G * m
        id = repeat(1:G, inner = m)
        x0 = randn(rng, n)
        A = let M = randn(rng, G, G); M * M' / G + I end
        d = sqrt.(diag(A)); K = A ./ (d * d')
        u = 0.8 .* (cholesky(Symmetric(K)).L * randn(rng, G))
        y = 0.3 .+ 0.5 .* x0 .+ u[id] .+ 0.7 .* randn(rng, n)
        f1 = drm(form, Gaussian(); data = (; y, x = x0, id), K = K)
        fs = drm(form, Gaussian(); data = (; y, x = x0 .* 1e7, id), K = K)
        @test is_converged(f1) && is_converged(fs)
        @test loglik(fs) ≈ loglik(f1) atol = 1e-8
        @test fs.theta[2] * 1e7 ≈ f1.theta[2] atol = 1e-8
    end
end

# Collapse companion: the same design with NO h-level effect has a true h variance of
# zero. For this seed the fitted h SD runs to the search floor (~1e-9, below the 1e-4
# boundary cut) and the Hessian is singular there. The shared status rules (#1554) test
# the boundary before the Hessian, so the fit is `:boundary` (as the NaN-covariance,
# small-SD case of test_convergence_status.jl), not `:not_converged`. (Not every seed
# collapses: seed 7 leaves an interior h SD of 0.108.)
@testset "#1050 cluster B: collapsed h variance reports boundary, not converged" begin
    rng = MersenneTwister(1)
    G = 40; m = 6; n = G * m
    id = repeat(1:G, inner = m)
    x0 = randn(rng, n)
    h = repeat(1:8, outer = n ÷ 8)
    y = 0.3 .+ 0.5 .* x0 .+ 0.8 .* randn(rng, G)[id] .+
        exp.(-0.3 .+ 0.1 .* x0) .* randn(rng, n)
    f = drm(bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ x)), Gaussian();
            data = (; y, x = x0, g = id, h))
    sd = re_sd(f)
    @test sd[:h] < 1e-4   # the h variance really collapsed
    @test sd[:g] > 1e-4
    @test !is_converged(f)
    @test convergence_status(f) === :boundary
end
