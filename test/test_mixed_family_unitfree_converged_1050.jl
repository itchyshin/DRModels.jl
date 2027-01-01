module TestMixedFamilyUnitFreeConverged1050

using Test
using Random
using DRModels

@testset "Mixed-family unit-free convergence (#1050)" begin
    rng = Random.Xoshiro(1050)
    n = 240
    z = randn(rng, n)
    u = randn(rng, n)
    fam1 = DRModels.Gaussian()
    fam2 = DRModels.Poisson()

    # An identified Gaussian × Poisson model with moderate shared loadings.
    y1 = 0.4 .+ 0.75 .* z .+ 0.6 .* u .+ 0.8 .* randn(rng, n)
    η2 = 0.9 .- 0.35 .* z .+ 0.5 .* u
    y2 = [DRModels._mf_rand(fam2, η, 1.0, 1.0, rng) for η in η2]

    # Only the predictor units change, spanning four orders of magnitude.
    x = 0.01 .* z
    scale = 1e4

    function fit_at(predictor; confint, g_tol = 1e-6)
        X = hcat(ones(n), predictor)
        return DRModels.fit_mixed_family(; y1, X1 = X, fam1,
                                        y2, X2 = X, fam2,
                                        K = 20, confint, g_tol)
    end

    # This route returns a NamedTuple (.converged and .loglik), and its
    # Wald-inference switch is confint rather than the DrmFit se keyword.
    @testset "confint = $se" for se in (true, false)
        base = fit_at(x; confint = se)
        scaled = fit_at(x .* scale; confint = se)

        @test base.converged
        @test scaled.converged
        @test isfinite(base.loglik) && base.loglik > -1e9
        @test isfinite(scaled.loglik) && scaled.loglik > -1e9
        @test isapprox(scaled.loglik, base.loglik; atol = 1e-4, rtol = 0)

        for (β, βscaled) in ((base.β1, scaled.β1), (base.β2, scaled.β2))
            @test isapprox(βscaled[1], β[1]; atol = 1e-4, rtol = 1e-4)
            # Compare slopes in the original z units so the absolute
            # tolerance has the same interpretation for both designs.
            @test isapprox(βscaled[2] * (0.01 * scale), β[2] * 0.01;
                           atol = 1e-4, rtol = 1e-4)
        end

        if se
            @test all(isfinite, base.rho_ci_wald)
            @test all(isfinite, scaled.rho_ci_wald)
        else
            @test all(isnan, base.rho_ci_wald)
            @test all(isnan, scaled.rho_ci_wald)
        end
    end

    @testset "Optim gradient acceptance is not stationarity" begin
        # A deliberately loose absolute tolerance accepts the starting point.
        # The unit-free check must independently reject this nonstationary fit,
        # even with Wald inference disabled (as in bootstrap refits).
        premature = fit_at(x; confint = false, g_tol = 1e12)
        @test isfinite(premature.loglik) && premature.loglik > -1e9
        @test !premature.converged
        @test all(isnan, premature.rho_ci_wald)
    end

    @testset "AGHQ checks stationarity without Wald inference" begin
        # Exercise nested differentiation through the adaptive quadrature
        # helper and its mode cache, without a long adaptive optimisation.
        m = 32
        X = hcat(ones(m), z[1:m])
        adaptive = DRModels.fit_mixed_family(;
            y1 = y1[1:m], X1 = X, fam1,
            y2 = y2[1:m], X2 = X, fam2,
            aghq = true, confint = false, g_tol = 1e12)
        @test isfinite(adaptive.loglik) && adaptive.loglik > -1e9
        @test !adaptive.converged
        @test all(isnan, adaptive.rho_ci_wald)
        @test eltype(adaptive.β1) == Float64
        @test adaptive.λ1 isa Float64
    end

    @testset "A flat finite-penalty sentinel is not convergence" begin
        # The constant Gaussian response has zero sample SD, so its initial
        # dispersion is finite. The balanced, intercept-free design cannot
        # fit that constant, and squaring its residual overflows at every
        # quadrature node. All inputs themselves are finite.
        m = 8
        huge = ldexp(1.0, 540)
        X1 = reshape(repeat([-1.0, 1.0], m ÷ 2), m, 1)
        sentinel = DRModels.fit_mixed_family(;
            y1 = fill(huge, m), X1, fam1,
            y2 = ones(m), X2 = ones(m, 1), fam2,
            K = 8, confint = false)
        @test sentinel.loglik == -1e10
        @test !sentinel.converged
        @test all(isnan, sentinel.rho_ci_wald)
    end
end

end # module TestMixedFamilyUnitFreeConverged1050
