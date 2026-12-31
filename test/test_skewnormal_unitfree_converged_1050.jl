module TestSkewNormalUnitFreeConverged1050

using DRModels
using Test
using Random

@testset "SkewNormal unit-free convergence (#1050)" begin
    rng = Random.Xoshiro(1050)
    n = 480
    # A half-normal plus independent Gaussian noise gives a skew-normal error
    # with slant 4, well away from the singular symmetric limit. Center the
    # predictor units around the two scales to keep both fits well conditioned.
    z = randn(rng, n)
    x = 0.01 .* z
    y = 1.0 .- 0.6 .* z .+ abs.(randn(rng, n)) .+ 0.25 .* randn(rng, n)
    scale = 1e4
    data = (; y, x)
    scaled_data = (; y, x = scale .* x)
    f = bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1))

    reference = drm(f, SkewNormal(); data = data,
                    control = DRModels.DRMControl(se = true))
    @test is_converged(reference)
    @test isfinite(loglik(reference))
    @test coef(reference, :nu)[1] > 0.5
    β = coef(reference, :mu)

    @testset "Predictor rescaling with se = $se" for se in (true, false)
        control = DRModels.DRMControl(se = se)
        fit = se ? reference : drm(f, SkewNormal(); data = data, control = control)
        scaled = drm(f, SkewNormal(); data = scaled_data, control = control)

        @test is_converged(fit)
        @test is_converged(scaled)
        @test loglik(fit) ≈ loglik(reference) atol = 1e-7 rtol = 0
        @test loglik(scaled) ≈ loglik(fit) atol = 1e-5 rtol = 0
        @test coef(fit, :mu) ≈ β rtol = 1e-6 atol = 1e-7
        @test coef(scaled, :mu)[1] ≈ coef(fit, :mu)[1] atol = 1e-5 rtol = 1e-5
        @test coef(scaled, :mu)[2] ≈ coef(fit, :mu)[2] / scale rtol = 1e-4 atol = 1e-9
        @test coef(scaled, :sigma)[1] ≈ coef(fit, :sigma)[1] atol = 1e-5 rtol = 1e-5
        @test coef(scaled, :nu)[1] ≈ coef(fit, :nu)[1] atol = 1e-4 rtol = 1e-4
    end

    @testset "An iteration cap is not convergence with SEs disabled" begin
        capped = drm(f, SkewNormal(); data = data,
                     control = DRModels.DRMControl(maxit = 1, se = false))
        @test !is_converged(capped)
    end
end

end # module TestSkewNormalUnitFreeConverged1050
