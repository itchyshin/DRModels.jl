# Julia 1.10: correlated Binomial SD bootstrap refits must converge with the
# fixture seed draw used in test_binomial_sd_bootstrap_nq_1334.jl (#1334).
using DRModels, Test, Random, StableRNGs
import Distributions

@testset "Binomial SD correlated bootstrap refit stability (#1334)" begin
    rng = StableRNG(20261020)
    G, m = 64, 18
    g = repeat(1:G, inner = m)
    z0_group = repeat([-1.0, 1.0], inner = G ÷ 2)
    z1_group = repeat([0.0, 1.0, 1.0, 0.0], inner = G ÷ 4)
    z0, z1 = z0_group[g], z1_group[g]
    x = repeat(range(-1.2, 1.2; length = m), outer = G)
    alpha0 = [-0.65, 0.55]
    alpha1 = [-0.75, 0.6]
    rho = 0.4
    tau0 = exp.(alpha0[1] .+ alpha0[2] .* z0_group)
    tau1 = exp.(alpha1[1] .+ alpha1[2] .* z1_group)
    u = randn(rng, 2, G)
    b0 = tau0 .* u[1, :]
    b1 = tau1 .* (rho .* u[1, :] .+ sqrt(1 - rho^2) .* u[2, :])
    eta = -0.1 .+ 0.25 .* x .+ b0[g] .+ x .* b1[g]
    p = 1 ./ (1 .+ exp.(-eta))
    y = Float64.(rand.(Ref(rng), Distributions.Bernoulli.(p)))
    data = (; y, x, z0, z1, g)
    slope_only = bf(
        @formula(y ~ x + (1 + x | g)),
        @formula(sd(g, coef(x)) ~ z1),
    )
    fit = DRModels._drm_binomial_sd_regression(slope_only, DRModels.Binomial(); data, nq=9)
    boot = bootstrap_result(
        fit; data, B = 1, rng = MersenneTwister(30), failures = :error,
    )
    @test boot.used == 1 && boot.failed == 0
end

@testset "warm start of a correlated refit whose cold start fails (#1334)" begin
    G, m = 64, 18
    g = repeat(1:G, inner = m)
    z1_group = repeat([0.0, 1.0, 1.0, 0.0], inner = G ÷ 4)
    x = repeat(range(-1.2, 1.2; length = m), outer = G)
    tau0 = exp.(-0.65 .+ 0.55 .* repeat([-1.0, 1.0], inner = G ÷ 2))
    tau1 = exp.(-0.75 .+ 0.6 .* z1_group)
    function draw(seed)
        rng = StableRNG(seed)
        u = randn(rng, 2, G)
        b0 = tau0 .* u[1, :]
        b1 = tau1 .* (0.4 .* u[1, :] .+ sqrt(1 - 0.4^2) .* u[2, :])
        p = 1 ./ (1 .+ exp.(-(-0.1 .+ 0.25 .* x .+ b0[g] .+ x .* b1[g])))
        return (; y = Float64.(rand(rng, G * m) .< p), x, z1 = z1_group[g], g)
    end
    form = bf(@formula(y ~ x + (1 + x | g)), @formula(sd(g, coef(x)) ~ z1))
    fit(data; kw...) =
        DRModels._drm_binomial_sd_regression(form, DRModels.Binomial(); data, nq = 9, kw...)
    # Parameter order: mu (intercept, x), slope log-SD (intercept, z1), intercept log-SD,
    # correlation.
    near = [-0.1, 0.25, -0.75, 0.6, -0.65, 0.4]
    far = [-0.1, 0.25, -0.65, -0.75, 0.6, 0.4]

    # From the default start this draw stops without meeting the gradient tolerance.
    data = draw(85)
    cold = fit(data)
    warm = fit(data; theta_warm = near)
    @test warm.converged
    @test loglik(warm) ≈ loglik(cold) atol = 1e-6

    # Here a poor warm start converges to a worse optimum, about 9 nats below the cold result.
    data = draw(67)
    @test loglik(fit(data; theta_warm = far)) >= loglik(fit(data)) - 1e-6

    # `bootstrap_result` passes the seed estimates on: on Julia 1.12.6 (Linux) the cold start
    # misses the tolerance for each of these four replicates, and the warm start converges.
    data = draw(1)
    seed_fit = fit(data)
    used = map((36, 105, 134, 383)) do k
        bootstrap_result(seed_fit; data, B = 1, rng = MersenneTwister(k)).used
    end
    @test sum(used) >= 1
end

@testset "the BackTracking retry is opt-in (#1334)" begin
    # Two iterations are too few for Rosenbrock, so the first run misses the tolerance.
    f(θ) = (1 - θ[1])^2 + 100 * (θ[2] - θ[1]^2)^2
    θ0 = [-1.2, 1.0]
    opts = DRModels.Optim.Options(g_tol = 1e-8, iterations = 2)
    plain = DRModels.Optim.optimize(DRModels._safe_objective(f), θ0, DRModels.Optim.LBFGS(), opts;
                                    autodiff = :forward)
    default = DRModels._optimize_with_fallback(f, θ0, 1e-8; opts)
    @test !DRModels.drm_optim_converged(plain)
    @test DRModels.Optim.minimizer(default) == DRModels.Optim.minimizer(plain)
    retried = DRModels._optimize_with_fallback(f, θ0, 1e-8; opts, retry = true)
    @test f(DRModels.Optim.minimizer(retried)) < f(DRModels.Optim.minimizer(plain))
end

@testset "only fits with an SD formula get the retry and the warm start (#1334)" begin
    G, m = 20, 10
    g = repeat(1:G, inner = m)
    z = repeat([0.0, 1.0], inner = G ÷ 2)
    function draw(seed)
        r = StableRNG(seed)
        x = randn(r, G * m); w = randn(r, G * m); u = randn(r, 3, G)
        eta = 0.2 .+ 0.3 .* x .+ 0.6 .* u[1, g] .+ x .* (0.5 .* u[2, g] .+ 0.2 .* u[1, g]) .+
              w .* (0.4 .* u[3, g])
        return (; y = Float64.(rand(r, G * m) .< 1 ./ (1 .+ exp.(-eta))), x, w, z = z[g], g)
    end
    # Without the retry this fit stops at a log-likelihood of -129.3337.
    form = bf(@formula(y ~ x + (1 + x | g)), @formula(sd(g, coef(x)) ~ z))
    fit = DRModels._drm_binomial_sd_regression(form, DRModels.Binomial(); data = draw(17), nq = 9)
    @test loglik(fit) > -129.25

    # A bare three-coefficient block uses the same fitter, but is left as it was: the warm start
    # is not used, even when the cold start misses the (here unreachable) tolerance. The
    # `converged` flag is not checked: it judges the estimates, not that tolerance.
    bare = bf(@formula(y ~ x + w + (1 + x + w | g)))
    data = draw(3)
    bare_fit(; kw...) = DRModels._drm_binomial_sd_regression(
        bare, DRModels.Binomial(); data, nq = 3, g_tol = 1e-300, kw...)
    cold = bare_fit()
    # Were the warm start used, these three would each return a slightly different optimum.
    for shift in (0.01, -0.01, 0.5)
        @test bare_fit(; theta_warm = cold.theta .+ shift).theta == cold.theta
    end
end
