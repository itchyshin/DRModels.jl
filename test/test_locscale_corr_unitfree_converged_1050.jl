module TestLocscaleCorrUnitfreeConverged1050

using Test
using Random: Xoshiro, rand
using LinearAlgebra: I
using SparseArrays: sparse
import DRModels
import Distributions

@testset "Independent slope-axis unit-free convergence (#1050)" begin
    rng = Xoshiro(1050)
    G, m = 16, 16
    n = G * m
    gidx = repeat(1:G, inner = m)
    Q = sparse(1.0 * I, G, G)

    # Cross the fixed predictor with the random-slope loading within every
    # group. Rescaling x then changes only the fixed coefficient's units.
    x = repeat([-1.0, -1.0, 1.0, 1.0], n ÷ 4)
    xs = repeat([-1.0, 1.0], n ÷ 2)
    b = repeat([-0.7, -0.4, 0.4, 0.7], G ÷ 4)
    λ = exp.(1.0 .+ 0.25 .* x .+ b[gidx] .* xs)
    y = [Float64(rand(rng, Distributions.Poisson(v))) for v in λ]
    Xψ = zeros(n, 0)

    function fit_slope(scale; se = true, g_tol = 1e-6)
        Xμ = hcat(ones(n), scale .* x)
        return DRModels._fit_slope_axis_re(
            Val(:poisson), y, Xμ, Xψ, xs, gidx, G, Q;
            se = se, g_tol = g_tol)
    end

    normal = fit_slope(1.0)
    @test normal.converged === true
    @test isfinite(normal.nll)
    @test normal.nll < 1e17
    @test normal.vcov !== nothing
    if normal.vcov !== nothing
        @test size(normal.vcov) == (5, 5)
        @test all(isfinite, normal.vcov[1:3, 1:3])
        @test all(i -> normal.vcov[i, i] > 0, 1:3)
        @test all(iszero, normal.vcov[4:5, :])
        @test all(iszero, normal.vcov[:, 4:5])
    end

    @testset "Predictor units and disabled standard errors" begin
        scaled = fit_slope(1000.0; se = false)
        @test scaled.converged === true
        @test scaled.vcov === nothing
        @test isapprox(scaled.nll, normal.nll; atol = 1e-4, rtol = 0.0)
        @test isapprox(1000.0 * scaled.beta_mu[2], normal.beta_mu[2];
                       atol = 1e-4, rtol = 1e-4)

        no_se = fit_slope(1.0; se = false)
        @test no_se.converged === true
        @test no_se.vcov === nothing
        @test isapprox(no_se.nll, normal.nll; atol = 1e-6, rtol = 0.0)
    end

    @testset "Optim gradient stop is not sufficient for stationarity" begin
        # A deliberately loose stopping tolerance accepts the initial point.
        # Its finite objective must not override the reduced Newton-step test.
        early = fit_slope(1.0; se = false, g_tol = 1e12)
        @test isfinite(early.nll)
        @test early.nll < 1e17
        @test early.nll > normal.nll + 1e-3
        @test early.converged === false
        @test early.vcov === nothing
    end
end

end # module TestLocscaleCorrUnitfreeConverged1050
