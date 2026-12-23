module TestBiasCorrectParity

using Test
using Random: Xoshiro
using LinearAlgebra: dot, tr
using StatsModels: @formula
import DRModels
using DRModels: bf, drm, bias_correct, coef, vcov

@testset "ft_bias_correct: generalized-delta value-level parity" begin
    @testset "Affine transform: zero curvature and exact delta-method SE" begin
        theta = [0.75, -0.40, 1.20]
        V = [0.090  0.018 -0.012;
             0.018  0.064  0.008;
            -0.012  0.008  0.040]
        a = -0.35
        c = [1.25, -0.80, 0.60]
        g = th -> a + dot(c, th)

        bc = bias_correct(theta, V, g)
        plugin = a + dot(c, theta)
        expected_se = sqrt(c' * V * c)

        # The public API names the raw plug-in value `estimate`, not `plugin`.
        @test bc isa NamedTuple
        @test abs(bc.bias) < 1e-10
        @test bc.estimate ≈ plugin rtol = 1e-12
        @test bc.corrected ≈ plugin rtol = 1e-12
        @test bc.corrected ≈ bc.estimate atol = 1e-10
        @test bc.se ≈ expected_se rtol = 1e-6
        @test bc.level == 0.95

        # Independently tabulated standard-normal 97.5th percentile.
        z95 = 1.959963984540054
        @test bc.ci.lower ≈ plugin - z95 * expected_se rtol = 1e-10
        @test bc.ci.upper ≈ plugin + z95 * expected_se rtol = 1e-10
    end

    @testset "Quadratic transform: exact Hessian contraction and additive correction" begin
        theta = [0.80, -0.35]
        # Nonzero covariance makes omission or double-counting of the mixed
        # derivative observable in the closed-form bias.
        V = [0.090 -0.024;
            -0.024  0.064]
        g = th -> th[1]^2 + 2 * th[1] * th[2] + 3 * th[2]^2
        H = [2.0 2.0; 2.0 6.0]
        grad = [2 * theta[1] + 2 * theta[2],
                2 * theta[1] + 6 * theta[2]]
        plugin = theta[1]^2 + 2 * theta[1] * theta[2] + 3 * theta[2]^2
        expected_bias = V[1, 1] + 2 * V[1, 2] + 3 * V[2, 2]
        expected_se = sqrt(grad' * V * grad)

        bc = bias_correct(theta, V, g; level = 0.95)

        @test expected_bias ≈ 0.5 * tr(H * V) rtol = 1e-12
        @test expected_bias > 0
        @test bc.bias ≈ expected_bias rtol = 1e-5
        @test bc.estimate ≈ plugin rtol = 1e-12
        # The epsilon-method convention is addition, not subtraction.
        @test bc.corrected ≈ plugin + expected_bias rtol = 1e-10
        @test bc.corrected ≈ bc.estimate + bc.bias rtol = 1e-12
        @test bc.corrected > bc.estimate
        @test bc.se ≈ expected_se rtol = 1e-6
        @test (bc.ci.lower + bc.ci.upper) / 2 ≈ bc.corrected rtol = 1e-10
    end

    @testset "Gaussian location-scale fit: exponential transform and CI levels" begin
        rng = Xoshiro(137805)
        n = 120
        x = collect(range(-1.5, 1.5; length = n))
        mu = 0.80 .+ 1.25 .* x
        sigma = exp.(-0.35 .+ 0.35 .* x)
        y = mu .+ sigma .* randn(rng, n)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ x)),
                  DRModels.Gaussian(); data = (; y, x))

        @test fit isa DRModels.DrmFit
        theta = coef(fit)
        V = vcov(fit)
        @test all(isfinite, theta)
        @test all(isfinite, V)
        @test size(V) == (length(theta), length(theta))

        # Resolve the log-sigma intercept from the fitted block metadata,
        # rather than assuming a particular coefficient ordering.
        sigma_block = only(findall(==(:sigma), first.(fit.blocks)))
        k = fit.blocks[sigma_block].second[1]
        g = th -> exp(th[k])
        m = theta[k]
        v = V[k, k]
        @test isfinite(v) && v > 0

        bc95 = bias_correct(fit, g; level = 0.95)
        direct = bias_correct(theta, V, g; level = 0.95)

        @test bc95.estimate ≈ direct.estimate rtol = 1e-10
        @test bc95.corrected ≈ direct.corrected rtol = 1e-10
        @test bc95.bias ≈ direct.bias rtol = 1e-10
        @test bc95.se ≈ direct.se rtol = 1e-10
        @test bc95.ci.lower ≈ direct.ci.lower rtol = 1e-10
        @test bc95.ci.upper ≈ direct.ci.upper rtol = 1e-10
        @test bc95.level == direct.level == 0.95

        # Independent analytic anchors prevent agreement between the two
        # dispatch paths from masking a shared numerical or sign error.
        plugin = exp(m)
        expected_bias = 0.5 * plugin * v
        expected_corrected = plugin * (1 + v / 2)
        expected_se = plugin * sqrt(v)
        @test bc95.estimate ≈ plugin rtol = 1e-10
        @test bc95.bias ≈ expected_bias rtol = 1e-10
        @test bc95.corrected ≈ expected_corrected rtol = 1e-10
        @test bc95.se ≈ expected_se rtol = 1e-10
        @test bc95.corrected > bc95.estimate > 0

        bc90 = bias_correct(fit, g; level = 0.90)
        bc99 = bias_correct(fit, g; level = 0.99)
        width = bc -> bc.ci.upper - bc.ci.lower
        @test 0 < width(bc90) < width(bc95) < width(bc99)

        # Changing the confidence level changes only the Wald multiplier.
        for (bc, level, z) in ((bc90, 0.90, 1.6448536269514722),
                               (bc95, 0.95, 1.959963984540054),
                               (bc99, 0.99, 2.5758293035489004))
            @test bc.level == level
            @test bc.estimate ≈ plugin rtol = 1e-10
            @test bc.bias ≈ expected_bias rtol = 1e-10
            @test bc.corrected ≈ expected_corrected rtol = 1e-10
            @test bc.se ≈ expected_se rtol = 1e-10
            @test bc.ci.lower ≈ expected_corrected - z * expected_se rtol = 1e-10
            @test bc.ci.upper ≈ expected_corrected + z * expected_se rtol = 1e-10
            @test width(bc) ≈ 2 * z * expected_se rtol = 1e-10
        end

        @test_throws ArgumentError bias_correct(fit, g; level = 1.0)
    end

    @testset "Guards: invalid confidence levels and covariance dimensions" begin
        theta = [0.4, -0.2]
        V = [0.09 0.01; 0.01 0.04]
        g = th -> exp(th[1])

        for level in (-0.1, 0.0, 1.0, 1.1, NaN, Inf, -Inf)
            @test_throws ArgumentError bias_correct(theta, V, g; level = level)
        end

        @test_throws DimensionMismatch bias_correct(theta, zeros(1, 1), g)
        @test_throws DimensionMismatch bias_correct(theta, zeros(2, 3), g)
        @test_throws DimensionMismatch bias_correct(theta, zeros(3, 2), g)
        @test_throws DimensionMismatch bias_correct(theta, zeros(3, 3), g)
    end

    @testset "Guards: non-finite inputs and degenerate delta variance" begin
        theta = [0.4, -0.2]
        g = th -> exp(th[1])

        # A partially flagged covariance is harmless when both gradient and
        # curvature vanish on the flagged coordinate.
        flagged_V = [0.04 NaN; NaN NaN]
        unaffected = bias_correct(theta, flagged_V, g)
        plugin = exp(theta[1])
        @test unaffected.estimate ≈ plugin rtol = 1e-12
        @test unaffected.bias ≈ 0.5 * plugin * 0.04 rtol = 1e-12
        @test unaffected.corrected ≈ plugin * (1 + 0.04 / 2) rtol = 1e-12
        @test unaffected.se ≈ plugin * sqrt(0.04) rtol = 1e-12
        @test isfinite(unaffected.ci.lower)
        @test isfinite(unaffected.ci.upper)

        # Dependence on a flagged coordinate means no SE was computed.
        affected = bias_correct(theta, flagged_V, th -> th[2])
        @test affected.estimate == theta[2]
        @test isnan(affected.se)
        @test isnan(affected.bias)
        @test isnan(affected.corrected)
        @test isnan(affected.ci.lower)
        @test isnan(affected.ci.upper)

        # A zero gradient alone is insufficient to discard a flagged
        # coordinate if the transform has nonzero curvature there.
        curved = bias_correct([0.4, 0.0], flagged_V, th -> th[2]^2)
        @test curved.estimate == 0.0
        @test isnan(curved.se)
        @test isnan(curved.bias)

        # In the vector/matrix overload, an entirely NaN covariance denotes
        # unavailable information, distinct from partial boundary flagging.
        missing_cov = bias_correct(theta, fill(NaN, 2, 2), g)
        @test missing_cov.estimate ≈ plugin rtol = 1e-12
        @test missing_cov.se == Inf
        @test isnan(missing_cov.bias)
        @test isnan(missing_cov.corrected)

        # Non-finite inputs propagate through the transform; the implementation
        # reports Inf for a non-finite delta variance rather than throwing.
        nonfinite_cov = bias_correct([0.4], fill(Inf, 1, 1), g)
        @test nonfinite_cov.estimate ≈ plugin rtol = 1e-12
        @test nonfinite_cov.se == Inf
        @test nonfinite_cov.bias == Inf
        @test nonfinite_cov.corrected == Inf

        nonfinite_theta = bias_correct([NaN], fill(0.04, 1, 1), g)
        @test isnan(nonfinite_theta.estimate)
        @test nonfinite_theta.se == Inf
        @test isnan(nonfinite_theta.bias)
        @test isnan(nonfinite_theta.corrected)

        # A negative variance is undefined, whereas a genuine zero variance
        # gives a well-defined point interval centered on the corrected value.
        negative = bias_correct([0.4], fill(-0.04, 1, 1), g)
        @test negative.se == Inf
        @test negative.ci.lower == -Inf
        @test negative.ci.upper == Inf

        stationary = bias_correct([0.0], fill(0.04, 1, 1), th -> th[1]^2)
        @test stationary.estimate == 0.0
        @test stationary.bias ≈ 0.04 rtol = 1e-12
        @test stationary.corrected ≈ 0.04 rtol = 1e-12
        @test stationary.se == 0.0
        @test stationary.ci.lower == stationary.corrected
        @test stationary.ci.upper == stationary.corrected
    end
end

end # module TestBiasCorrectParity
