# #1795: when a clamp is active, the stored sigma and Tweedie power are the values the
# likelihood scored, so the log-likelihood can be rebuilt from them.

module Test1795StoredScoredScale

using DRModels
using Test, StableRNGs
import Distributions

@testset "NB2 sd(g, sigma): stored sigma is the scored one" begin
    # Counts with less spread than a Poisson: log sigma runs past its limit of -4.
    g = repeat(1:12, inner = 12)
    y = Float64.(4 .+ mod.(1:length(g), 3))
    f = bf(@formula(y ~ 1), @formula(sigma ~ 1 + (1 | g)), @formula(sd(g, sigma) ~ 1))
    fit = drm(f, NegBinomial2(); data = (; y, g), se = false)
    b = only(coef(fit, :sigma))
    @test b < -4.1                              # the coefficient is left as it is
    modes = fit.scales[:sigma_random_effect]
    @test sigma(fit) == exp.(clamp.(b .+ modes[g], -4.0, 4.0))
    @test minimum(sigma(fit)) == exp(-4.0)
end

@testset "Tweedie: stored power is the scored one" begin
    # Gamma data have no zeros and variance mu^2: the power runs to its limit near 2.
    rng = StableRNG(1795)
    n = 120
    g = repeat(1:12, inner = 10)
    y = rand(rng, Distributions.Gamma(3.0, 1.0), n)
    top = DRModels._logit12(12.0)

    fit = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1), @formula(nu ~ 1)), Tweedie(); data = (; y),
              control = DRMControl(se = false))
    @test only(coef(fit, :nu)) > 12.0
    @test all(==(top), fit.scales[:nu])
    s = fit.scales[:sigma]
    @test sum(DRModels._logpdf_tweedie(y[i], fitted(fit)[i], s[i]^2, fit.scales[:nu][i]) for i in 1:n) ≈
          loglik(fit) rtol = 1e-10

    for f in (bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 1)),
              bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 1), @formula(sd(g) ~ 1)))
        fr = drm(f, Tweedie(); data = (; y, g))
        @test only(coef(fr, :nu)) > 12.0
        @test all(==(top), fr.scales[:nu])
    end

    # The independent-slopes engine clamps both predictors in its kernel as well.
    kind = Val(:tweedie)
    @test DRModels._indep_nu_scale(kind, [-40.0, 0.3, 40.0]) == DRModels._logit12.([-12.0, 0.3, 12.0])
    @test DRModels._indep_sigma_scale(kind, [-18.0, 0.3, 18.0]) == exp.([-15.0, 0.3, 15.0])
end

end # module
