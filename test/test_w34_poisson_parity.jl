using DRModels
using Test
import ForwardDiff

@testset "Fixed-effect ZIP scores the full zero-inflation logit" begin
    data = (y = [0, 0, 0, 0, 1, 2, 3, 4],)
    fit = drm(bf(@formula(y ~ 1), @formula(zi ~ 1)), Poisson(); data = data)

    # Evaluate the stored objective independently of the fitted coefficients.
    # BigFloat keeps both mixture probabilities representable even at ±1000.
    for (rate, z) in ((2.0, 0.0), (2.0, 1000.0), (1200.0, -1000.0))
        p = inv(1 + exp(-BigFloat(z)))
        q = inv(1 + exp(BigFloat(z)))
        λ = BigFloat(rate)
        expected = -4 * log(p + q * exp(-λ)) -
                   sum(log(q * exp(-λ) * λ^k / factorial(k)) for k in 1:4)
        θ = [log(rate), z]
        @test fit.nll(θ) ≈ Float64(expected) rtol = 1e-12
        if !iszero(z)
            # Four positives pay for the upper tail. At rate 1200 the four
            # zeros are almost entirely structural even at logit -1000.
            @test ForwardDiff.gradient(fit.nll, θ)[2] ≈ 4 * sign(z) atol = 1e-12
        end
    end
end
