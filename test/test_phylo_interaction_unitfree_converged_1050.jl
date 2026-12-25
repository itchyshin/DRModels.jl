module TestPhyloInteractionUnitFreeConverged1050

using Test
using DRModels
using Random
using LinearAlgebra

@testset "phylo interaction: unit-free convergence (#1050)" begin
    rng = Random.Xoshiro(1050)

    # Eight independent four-cell blocks, each with nontrivial correlations
    # on both sides of the interaction. Signed Cholesky columns give the
    # residuals exactly the target second moment across the eight blocks,
    # keeping both variance components away from their boundaries.
    A = [1.0 0.8; 0.8 1.0]
    C_B = [1.0 0.6; 0.6 1.0]
    C_A = kron(Matrix{Float64}(I, 8, 8), A)
    L = cholesky(Symmetric(kron(A, C_B) + 0.25I)).L
    residual = vec(kron(Matrix(L), [2.0 -2.0]))
    n = length(residual)

    # Each opposite-sign block pair shares its predictor value, so the
    # residuals are orthogonal to both mean columns in the GLS metric.
    z = randn(rng, 4)
    z .-= sum(z) / length(z)
    x = repeat(z; inner = 8)
    y = 0.7 .+ 1.2 .* x .+ residual
    X = hcat(ones(n), x)
    munames = ["(Intercept)", "x"]

    fit = fit_phylo_interaction(y, X, C_A, C_B; munames)
    @test fit.converged
    @test is_converged(fit)
    @test isfinite(loglik(fit))
    @test coef(fit, :mu) ≈ [0.7, 1.2] atol = 1e-6
    @test re_sd(fit)[:interaction] ≈ 1.0 atol = 1e-4
    @test exp(coef(fit, :sigma)[1]) ≈ 0.5 atol = 1e-4

    @testset "predictor rescaling preserves the fitted model" begin
        scale = 1e-3
        Xscaled = hcat(ones(n), x .* scale)
        scaled = fit_phylo_interaction(y, Xscaled, C_A, C_B; munames)
        @test is_converged(scaled)
        @test isfinite(loglik(scaled))
        @test loglik(scaled) ≈ loglik(fit) atol = 1e-7 rtol = 1e-9
        β = coef(fit, :mu)
        βscaled = coef(scaled, :mu)
        @test βscaled[1] ≈ β[1] atol = 1e-6
        @test βscaled[2] ≈ β[2] / scale rtol = 1e-6
        @test Xscaled * βscaled ≈ X * β atol = 1e-5
    end

    @testset "an overly loose optimizer tolerance is not stationarity" begin
        # The initial equal variance split differs from the fixture's
        # interior optimum. Optim's gradient flag alone must not accept it.
        premature = fit_phylo_interaction(y, X, C_A, C_B;
                                            munames, g_tol = 1e6)
        @test !premature.converged            # the fitter's own flag, which `is_converged` does not show
        @test !is_converged(premature)
        @test loglik(premature) < loglik(fit) - 1e-3
    end
end

end # module TestPhyloInteractionUnitFreeConverged1050
