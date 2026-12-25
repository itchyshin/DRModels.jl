module TestZeroOneBetaUnitFreeConverged1050

using DRModels
using Test
import Random
import Distributions

@testset "ZeroOneBeta unit-free convergence (#1050)" begin
    rng = Random.Xoshiro(1050)
    n = 320
    x = rand(rng, n) .- 0.5
    y = Vector{Float64}(undef, n)
    φ = 12.0

    # Balanced boundary counts keep both mixture logits well identified.
    # Reuse the same interior observations for every fit.
    for i in eachindex(y)
        if i % 8 == 0
            y[i] = 0.0
        elseif i % 8 == 1
            y[i] = 1.0
        else
            μ = 1 / (1 + exp(-(0.2 + 1.6 * x[i])))
            y[i] = rand(rng, Distributions.Beta(μ * φ, (1 - μ) * φ))
        end
    end

    f = bf(@formula(y ~ x), @formula(sigma ~ 1),
           @formula(zoi ~ 1), @formula(coi ~ 1))
    data = (; y, x)
    scale = 1e3
    scaled_data = (; y, x = x .* scale)

    fit = drm(f, ZeroOneBeta(); data = data, se = true)
    fit_no_se = drm(f, ZeroOneBeta(); data = data, se = false)

    @testset "Convergence without covariance estimation" begin
        @test fit.converged
        @test fit_no_se.converged
        @test all(isfinite, fit.vcov)
        @test all(isnan, fit_no_se.vcov)
        @test size(fit_no_se.vcov) == size(fit.vcov)
        @test isfinite(loglik(fit))
        @test loglik(fit_no_se) ≈ loglik(fit) atol = 1e-7
        @test coef(fit_no_se, :mu) ≈ coef(fit, :mu) atol = 1e-7
    end

    @testset "Premature optimizer success, se = $se" for se in (true, false)
        # A deliberately loose raw-gradient tolerance accepts the starting
        # point, whose zero slope is far from the fitted optimum. The
        # independent unit-free stationarity check must reject that fit.
        early = drm(f, ZeroOneBeta(); data = data, se = se, g_tol = 1e6)
        @test isfinite(loglik(early))
        @test loglik(early) < loglik(fit) - 1.0
        @test !early.converged
        if !se
            @test all(isnan, early.vcov)
        end
    end

    @testset "Predictor rescaling, se = $se" for se in (true, false)
        reference = se ? fit : fit_no_se
        scaled = drm(f, ZeroOneBeta(); data = scaled_data, se = se)

        @test scaled.converged
        @test isfinite(loglik(scaled))
        @test loglik(scaled) ≈ loglik(reference) atol = 1e-5

        β = coef(reference, :mu)
        βscaled = coef(scaled, :mu)
        @test βscaled[1] ≈ β[1] atol = 1e-4
        @test βscaled[2] * scale ≈ β[2] atol = 1e-4
        for parameter in (:sigma, :zoi, :coi)
            @test coef(scaled, parameter) ≈ coef(reference, parameter) atol = 1e-4
        end

        if se
            @test all(isfinite, scaled.vcov)
        else
            @test all(isnan, scaled.vcov)
        end
    end
end

end # module TestZeroOneBetaUnitFreeConverged1050
