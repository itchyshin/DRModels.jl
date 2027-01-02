using Test, DRModels

# Rechecked on Totoro with pkgload::load_all at drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b.
@testset "drm_prior_sd_gamma argument order and defaults" begin
    p = drm_prior_sd_gamma(; group="site", shape=2.5, rate=1.7)
    @test (p.dpar, p.group, p.coef, p.shape, p.rate) == (:mu, "site", "(Intercept)", 2.5, 1.7)
    @test drm_prior_sd_gamma("mu"; group="site", shape=2.5, rate=1.7) == p
    @test drm_prior_sd_gamma(:mu, "site"; shape=2.5, rate=1.7) == p
    @test drm_prior_sd_gamma("mu", "site"; shape=2.5, rate=1.7) == p
    @test drm_prior_sd_gamma("mu", "site", "(Intercept)"; shape=2.5, rate=1.7) == p
    @test drm_prior_sd_gamma("mu", "site", "(Intercept)", 2.5; rate=1.7) == p
    @test drm_prior_sd_gamma("mu", "site", "(Intercept)", 2.5, 1.7) == p

    # R matches the first three positional arguments to dpar, group and coef.
    @test_throws UndefKeywordError drm_prior_sd_gamma("site", 2.5, 1.7)
    @test_throws ArgumentError drm_prior_sd_gamma(; group="site", shape=2.5, rate=true)
    @test_throws ArgumentError drm_prior_sd_gamma("mu", missing, "(Intercept)", 2.5, 1.7)
    @test_throws ArgumentError drm_prior_sd_gamma("mu", "site", missing, 2.5, 1.7)
    @test_throws ArgumentError drm_prior_sd_gamma(missing, "site", "(Intercept)", 2.5, 1.7)
    @test_throws ArgumentError drm_prior_sd_gamma("mu", "site", "(Intercept)", 2.5, true)
    @test_throws ArgumentError drm_prior_sd_gamma("mu", "site", "x", 2.5, 1.7)
    @test_throws ArgumentError drm_prior_sd_gamma("mu", "site", "(Intercept)", 1, 1.7)
    @test_throws ArgumentError drm_prior_sd_gamma("mu", "site", "(Intercept)", 2.5, Inf)
end

@testset "drm_prior_sd_gamma Gaussian MAP against drmTMB" begin
    data = (y=[0.2, 1.1, 1.3, 1.1, 1.4, 2.2, 1.6, 2.7, 2.5, 2.8, 3.1, 4.2],
            x=repeat(-1:1, 4), site=repeat(1:4; inner=3))
    # R used the same rows with site as a factor and the same five positional arguments.
    # fit <- drmTMB(bf(y ~ x + (1 | site)), family=gaussian(), data=d, priors=drm_priors(p))
    p = drm_prior_sd_gamma("mu", "site", "(Intercept)", 2.5, 1.7)
    fit = drm(bf(@formula(y ~ x + (1 | site))), Gaussian(); data, priors=drm_priors(p))
    @test fit.converged
    @test fit.estim_method == :MAP
    # fit$opt$par contains the two mean coefficients, log(sigma) and log(site SD).
    @test fit.theta ≈ [2.0166666666666666, 0.5625000000011986,
                       -1.315979210338812, -0.09924496454193509] atol=1e-6
    @test exp(fit.theta[end]) ≈ 0.9055208603494828 atol=1e-6
    # -dgamma(site_sd, shape=2.5, rate=1.7, log=TRUE) on the natural SD scale.
    @test fit.penalty.sd_penalty ≈ 0.6463651522245165 atol=1e-6
    @test fit.loglik ≈ -8.377015274813825 atol=1e-6
    @test fit.nll(fit.theta) ≈ 9.023380427038342 atol=1e-8
end
