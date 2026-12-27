using Test
using DRModels
import Distributions
import ForwardDiff

@testset "Wave 32 Beta mean and shape guards" begin
    y = [0.15, 0.25, 0.4, 0.55, 0.65, 0.8]
    fit = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Beta(); data = (; y))
    raw = 1 / (1 + exp(-only(coef(fit, :mu))))
    @test all(m -> isapprox(m, 1e-12 + (1 - 2e-12) * raw; atol = 1e-15), fitted(fit))

    # Evaluate the stored objective at known coefficients, independent of the optimum.
    reference(a, b) = -sum(Distributions.logpdf(Distributions.Beta(a, b), yi) for yi in y)

    @test fit.nll([0.0, -log(2.0)]) ≈ reference(2.0, 2.0) atol = 1e-12

    # With unit precision only the smaller shape hits the floor.
    for (eta, a, b) in ((-1000.0, 1e-8, 1 - 1e-12), (1000.0, 1 - 1e-12, 1e-8))
        @test fit.nll([eta, 0.0]) ≈ reference(a, b) atol = 1e-10
        @test all(isfinite, ForwardDiff.hessian(fit.nll, [eta, 0.0]))
    end

    # Both shapes hit the floor, so the likelihood is locally constant.
    @test fit.nll([0.0, 12.0]) ≈ reference(1e-8, 1e-8) atol = 1e-10
    @test iszero(ForwardDiff.gradient(fit.nll, [0.0, 12.0]))

    # At higher precision the guarded mean alone determines the smaller shape.
    phi = exp(12.0)
    @test fit.nll([-1000.0, -6.0]) ≈ reference(1e-12 * phi, (1 - 1e-12) * phi) atol = 1e-8
end
