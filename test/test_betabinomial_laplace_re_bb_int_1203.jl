# Parity-scorecard row `re_bb_int` (2026-12-03, #1692): `marginal = :Laplace` for BetaBinomial() with one
# ordinary random intercept `(1 | g)`. It was refused ("not available on this route") although Poisson,
# Binomial, NegBinomial2, Gamma, Beta and others take the opt-in; drmTMB fits this model by TMB's Laplace.
# The one-node adaptive quadrature of `_fit_betabinomial_ranef` (K = 1) is the Laplace approximation.
# Reference: drmTMB 0.7.1 on exactly this data (scorecard seed 20261203, columns ybb, failbb, x, f, g, h):
#   drmTMB(bf(cbind(ybb, failbb) ~ x + f + (1 | g), sigma ~ 1), family = beta_binomial(), data = d)
using DRModels, Test

@testset "BetaBinomial marginal = :Laplace on (1 | g) matches drmTMB (scorecard re_bb_int)" begin
    lines = readlines(joinpath(@__DIR__, "fixtures", "betabinomial_laplace_re_bb_int_1203.csv"))
    rows = [split(l, ',') for l in lines[2:end]]
    d = (ybb = [parse(Int, r[1]) for r in rows], failbb = [parse(Int, r[2]) for r in rows],
         x = [parse(Float64, r[3]) for r in rows], f = String[r[4] for r in rows],
         g = String[r[5] for r in rows], h = String[r[6] for r in rows])
    fm = bf(@formula(cbind(ybb, failbb) ~ x + f + (1 | g)), @formula(sigma ~ 1))
    fit = drm(fm, BetaBinomial(); data = d, marginal = :Laplace)
    @test fit.converged
    @test fit.marginal === :Laplace
    @test loglikelihood(fit) ≈ -735.5613823826 atol = 1e-6
    @test coef(fit, :mu) ≈ [0.1367954422, 0.5997169237, 0.3361992183] atol = 1e-5
    @test coef(fit, :sigma)[1] ≈ -0.8229727692 atol = 1e-5
    @test coef(fit, :resd)[1] ≈ -0.8194931954 atol = 1e-4
    # Without the keyword the default quadrature route is unchanged (a different integrator, so a different logLik).
    la = drm(fm, BetaBinomial(); data = d)
    @test la.marginal === :LA
    @test abs(loglikelihood(la) - loglikelihood(fit)) > 1e-6
    # Other shapes are refused, never rerouted.
    @test_throws ArgumentError drm(bf(@formula(cbind(ybb, failbb) ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1)),
                                   BetaBinomial(); data = d, marginal = :Laplace)
    @test_throws ArgumentError drm(bf(@formula(cbind(ybb, failbb) ~ x + (1 + x | g)), @formula(sigma ~ 1)),
                                   BetaBinomial(); data = d, marginal = :Laplace)
end
