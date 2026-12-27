using DRModels, Test
import ForwardDiff

@testset "Truncated Poisson log mass across log rates" begin
    logp = DRModels._truncated_poisson_logmass
    for eta in (-50.0, -25.0, log(0.001) - 1e-8, log(0.001) + 1e-8, 0.0, 2.0)
        # P(1 | positive) = λ / expm1(λ). Evaluate independently at high precision.
        rate = exp(big(eta))
        ref = Float64(log(rate / expm1(rate)))
        @test logp(1, eta, 0.0) ≈ ref rtol = 5e-12
        @test logp(2, eta, log(2.0)) ≈ ref + eta - log(2.0)
    end
    @test logp(1, -800.0, 0.0) == 0.0
    @test logp(2, -800.0, log(2.0)) == -800.0 - log(2.0)
    @test logp(1, 40.0, 0.0) ≈ 40.0 - exp(40.0)
    for eta in (-50.0, 40.0)
        score = t -> ForwardDiff.derivative(x -> logp(1, x, 0.0), t)
        expected = eta < 0 ? -exp(eta)/2 : -exp(eta)
        @test score(eta) ≈ expected
        @test ForwardDiff.derivative(score, eta) ≈ expected
    end
end

@testset "Truncated Poisson fixed objective respects offsets and zero weights" begin
    data = (; y = [1, 2, 3, 2, 2], x = [0., 0., 0., 1., -1.], z = [0., 0., 0., 2., 0.])
    f = bf(@formula(y ~ x + offset(z)))
    fit = drm(f, TruncatedPoisson(); data, se = false)
    base = 3 + log(12.0) + 3 * log1p(-exp(-1.0))
    @test fit.nll([0., 38.]) ≈ base + exp(40.) - 80. + 38. + 2 * log(2.)
    weighted = drm(f, TruncatedPoisson(); data, weights = [1., 1., 1., 0., 1.], se = false)
    @test weighted.nll([0., 800.]) ≈ base + 800. + log(2.)
end
