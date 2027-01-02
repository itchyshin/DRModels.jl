module TestGaussianRsSigmaRanefUnitfreeConverged1050

using Test
using DRModels
using Random: Xoshiro
using LinearAlgebra: norm
using ForwardDiff

@testset "#1050 Gaussian random-slope mean + sigma random intercept: unit-free convergence" begin
    rng = Xoshiro(1050960)
    G, m = 16, 16
    n = G * m
    g = repeat(1:G, inner = m)
    x = randn(rng, n)

    # Balanced, independent group effects keep all three variance components
    # identifiable and the mean random-effect correlation away from ±1.
    b0 = repeat([-0.35, 0.35], 8)
    b1 = repeat([-0.22, -0.22, 0.22, 0.22], 4)
    δ = repeat([-0.5, 0.5], inner = 8)
    y = 0.3 .+ 0.4 .* x .+ b0[g] .+ b1[g] .* x .+
        0.35 .* exp.(δ[g]) .* randn(rng, n)

    function fit_at(xv, g_tol = 1e-8)
        Xμ = hcat(ones(n), xv)
        Xσ = ones(n, 1)
        return DRModels._fit_rs_sigma_ranef_gaussian(
            Gaussian(), y, Xμ, Xσ, g, G, xv,
            ["(Intercept)", "x"], ["(Intercept)"], "g", g_tol)
    end

    @testset "Interior fit and predictor rescaling" begin
        fit = fit_at(x)
        @test fit.marginal === :Laplace
        @test fit.converged === true
        @test isfinite(loglik(fit))
        @test all(isfinite, coef(fit))

        # Rescale the fixed and random slopes together, leaving y unchanged.
        scaled = fit_at(1000.0 .* x)
        @test scaled.converged === true
        @test isfinite(loglik(scaled))
        @test loglik(scaled) ≈ loglik(fit) atol = 1e-4 rtol = 1e-7
        @test 1000.0 * coef(scaled)[2] ≈ coef(fit)[2] atol = 1e-4 rtol = 1e-4
    end

    @testset "Optimizer gradient stop is not sufficient for stationarity" begin
        # A deliberately loose Optim tolerance accepts the non-stationary
        # interior start immediately, including on the attempted restart.
        # This route exposes neither an iteration-limit nor an se keyword.
        stopped = fit_at(x, 1e12)
        @test isfinite(loglik(stopped))
        @test stopped.converged === false
        θ = coef(stopped)
        grad = ForwardDiff.gradient(stopped.nll, θ)
        @test all(isfinite, grad)
        @test norm(grad, Inf) > 1e-2
    end
end

end # module TestGaussianRsSigmaRanefUnitfreeConverged1050
