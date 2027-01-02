module TestLocscaleSigmaUnitfreeConverged1050

using Test
using DRModels
using Random: Xoshiro
using LinearAlgebra: diag
import Distributions

function sigma_design()
    rng = Xoshiro(1050)
    G = 16
    nper = 12
    n = G * nper
    gidx = repeat(1:G, inner = nper)
    # Balance the mean predictor within each group and give the groups a
    # substantial scale contrast to keep the RE variance away from zero.
    x = repeat([-0.02, 0.02], n ÷ 2)
    y = Vector{Float64}(undef, n)
    for i in eachindex(y)
        μ = exp(log(3.0) + 8.0 * x[i])
        ψ = log(3.0) + (isodd(gidx[i]) ? -0.75 : 0.75)
        α = exp(ψ)
        y[i] = rand(rng, Distributions.Gamma(α, μ / α))
    end
    return (; y, x, gidx, G)
end

function sigma_fit(d; multiplier = 1.0, se = true, g_tol = 1e-6)
    n = length(d.y)
    Xμ = hcat(ones(n), multiplier .* d.x)
    Xψ = ones(n, 1)
    return DRModels._fit_sigma_axis_re(
        DRModels.Gamma(), Val(:gamma), d.y, Xμ, Xψ, d.gidx, d.G,
        ["(Intercept)", "x"], ["(Intercept)"], "g";
        link = :log, se = se, g_tol = g_tol)
end

@testset "σ-axis RE unit-free stationarity (#1050)" begin
    d = sigma_design()

    @testset "Interior fits, predictor units and Wald covariance" begin
        base = sigma_fit(d; se = true)
        scaled = sigma_fit(d; multiplier = 1000.0, se = true)

        for fit in (base, scaled)
            @test fit.converged
            @test is_converged(fit)
            @test isfinite(loglik(fit))
            @test re_sd(fit)[:g_logsigma] > 0
            V = vcov(fit)
            @test size(V) == (4, 4)
            @test all(isfinite, V)
            @test all(>(0), diag(V))
        end

        @test loglik(scaled) ≈ loglik(base) atol = 1e-4 rtol = 1e-7
        @test coef(scaled)[2] * 1000 ≈ coef(base)[2] atol = 1e-3 rtol = 1e-4
    end

    @testset "Unit-free stationarity with disabled standard errors" begin
        base = sigma_fit(d; se = false)
        scaled = sigma_fit(d; multiplier = 1000.0, se = false)

        # With se=false the Wald covariance is intentionally unavailable.
        # Check the fitter's stationarity flag directly, independently of
        # covariance-based diagnostics in the public convergence status.
        for fit in (base, scaled)
            @test fit.converged
            @test isfinite(loglik(fit))
            @test size(vcov(fit)) == (4, 4)
            @test all(isnan, vcov(fit))
        end

        @test loglik(scaled) ≈ loglik(base) atol = 1e-4 rtol = 1e-7
        @test coef(scaled)[2] * 1000 ≈ coef(base)[2] atol = 1e-3 rtol = 1e-4
    end

    @testset "Optim gradient tolerance cannot certify a nonstationary start" begin
        # This route has no iteration-limit keyword. An intentionally loose
        # tolerance makes Optim accept the starting point before taking a step.
        # The independent stationarity check must still reject that point.
        stopped = sigma_fit(d; se = false, g_tol = 1e12)
        @test isfinite(loglik(stopped))
        # A missing covariance must not make this negative control pass
        # merely because the public diagnostic reports a degenerate fit.
        @test !stopped.converged
        @test coef(stopped)[end] ≈ log(0.3) atol = 1e-12
        @test all(isnan, vcov(stopped))
    end
end

end # module TestLocscaleSigmaUnitfreeConverged1050
