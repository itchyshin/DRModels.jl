using DRModels, Test
import ForwardDiff, Distributions
using StableRNGs: StableRNG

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

# Without the clip a line-search trial point can overflow (finite objective, NaN gradient), and
# HagerZhang then asserts `isfinite(phi_c) && isfinite(dphi_c)`. These data did.
@testset "Truncated Poisson sd() fit survives an overflowing line-search probe" begin
    rng = StableRNG(24); G = 30; m = 10; n = G * m
    g = repeat(1:G, inner = m); z = repeat([-1.0, 1.0], inner = G ÷ 2)[g]; x = randn(rng, n)
    b = exp.(-0.7 .+ 0.3 .* repeat([-1.0, 1.0], inner = G ÷ 2)) .* randn(rng, G)
    positive(λ) = while true
        v = rand(rng, Distributions.Poisson(λ)); v > 0 && return v
    end
    y = [positive(exp(0.5 + 0.2x[i] + b[g[i]])) for i in 1:n]
    fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sd(g) ~ z)), TruncatedPoisson();
              data = (; y, x, g, z), se = false)
    @test fit.converged
    @test fit.loglik ≈ -434.677334 atol = 1e-5          # main at 5c09e96f7
end

# Mostly-one counts: a group SD can run to zero, far enough for the AD Hessian to underflow to
# NaN, and the fit then threw. These data did.
@testset "Truncated Poisson sd() fit with an SD that runs to zero returns" begin
    rng = StableRNG(5); G = 10; m = 10; n = G * m
    g = repeat(1:G, inner = m); z = repeat([-1.0, 1.0], inner = G ÷ 2)[g]; x = randn(rng, n)
    b = exp.(-0.7 .+ 0.3 .* repeat([-1.0, 1.0], inner = G ÷ 2)) .* randn(rng, G)
    positive(λ) = while true
        v = rand(rng, Distributions.Poisson(λ)); v > 0 && return v
    end
    y = [positive(exp(-2.5 + 0.8x[i] + b[g[i]])) for i in 1:n]
    fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sd(g) ~ z)), TruncatedPoisson();
              data = (; y, x, g, z))
    @test fit.converged
    @test fit.loglik ≈ -22.480043 atol = 1e-5           # main at 5c09e96f7
    @test all(isfinite, [fit.vcov[1, 1], fit.vcov[2, 2]])
    @test all(isnan, [fit.vcov[3, 3], fit.vcov[4, 4]])  # the SD coefficients are not identified
end
