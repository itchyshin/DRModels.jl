using Test, DRModels

@testset "LogNormal weighted likelihood at extreme log SD" begin
    # The last row has zero weight. The only retained row at x = 1 has log y = 0.
    data = (y = exp.([-1.0, 1.0, -1.0, 1.0, 0.0, 0.0]),
            x = [-1.0, -1.0, 0.0, 0.0, 1.0, 1.5])
    f = bf(@formula(y ~ 1), @formula(sigma ~ x))
    fit = drm(f, LogNormal(); data, weights = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0])

    # At slope -250 only the discarded row overflows exp(-2 log σ).
    # At both slopes the retained x = 1 row has standardized residual -1.
    for slope in (-250.0, -400.0)
        μ = exp(slope)
        # Jacobians cancel. The five log SDs sum to -slope, and the two
        # residuals at x = -1 contribute less than machine precision.
        expected = 2.5 * log(2π) - slope + 1.5
        @test fit.nll([μ, 0.0, slope]) ≈ expected atol = 1e-10 rtol = 0
    end
end
