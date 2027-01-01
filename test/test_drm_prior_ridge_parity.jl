using Test, DRModels

# drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b, pkgload::load_all on Totoro.
@testset "drm_prior_ridge against drmTMB" begin
    @testset "argument order and selection" begin
        p = drm_prior_ridge(dpar="mu", coef="all", lambda=2.5, intercept="exclude")
        @test (p.kind, p.dpar, p.coef, p.intercept) == (:ridge, :mu, "all", :exclude)
        @test (p.mean, p.precision, p.constant) == (0.0, 2.5, 0.0)
        @test drm_prior_ridge(:mu; coef=:all, lambda=2.5, intercept=:exclude) == p
        @test drm_prior_ridge("mu", "all"; lambda=2.5, intercept="exclude") == p
        @test drm_prior_ridge("mu", "all", 2.5; intercept="exclude") == p
        @test drm_prior_ridge("mu", "all", 2.5, "exclude") == p
        for dpar in ("mu", "sigma", "mu1", "mu2")
            @test drm_prior_ridge(dpar, "x", 0) == drm_prior_ridge(; dpar, coef="x", lambda=0)
        end
    end

    @testset "invalid arguments" begin
        for dpar in ("nu", :rho12, "", missing)
            @test_throws ArgumentError drm_prior_ridge(; dpar, coef="x", lambda=1)
        end
        for lambda in (true, false, -1, Inf, NaN, missing, "1", [1, 2])
            @test_throws ArgumentError drm_prior_ridge(; dpar=:mu, coef="x", lambda)
        end
        @test_throws ArgumentError drm_prior_ridge(:mu, "x", true)
        @test_throws ArgumentError drm_prior_ridge(:mu, missing, 1)
        @test_throws ArgumentError drm_prior_ridge(:mu, "", 1)
        @test_throws ArgumentError drm_prior_ridge(:mu, "all", 1)
        @test_throws ArgumentError drm_prior_ridge(:mu, "all", 1, "maybe")
        @test_throws ArgumentError drm_prior_ridge(:mu, "x", 1, "include")
        @test_throws ArgumentError drm_prior_ridge(:mu, "all", 1, missing)
    end

    @testset "Gaussian fits" begin
        data = (y=[0.2, 1.1, 1.3, 1.1, 1.4, 2.2, 1.6, 2.7, 2.5, 2.8, 3.1, 4.2],
                x=repeat(-1:1, 4))
        # R used drmTMB(bf(y ~ x), family=gaussian(), data=d, priors=pr).
        # In each row: opt$par (intercept, slope, log sigma), logLik, penalty,
        # opt$objective. The penalty is the objective plus the data log likelihood.
        cases = (
            (drm_priors(drm_prior_ridge("mu", "all", 2.5, "exclude"),
                        drm_prior_ridge("sigma", "(Intercept)", 0.75)), :MAP,
             [2.0166666666666666, 0.4375902158791931, -0.0452701663797312],
             -16.467044089506626, 0.2401250167780056, 16.707169106284642),
            (drm_priors(drm_prior_ridge("mu", "all", 2.5, "include")), :MAP,
             [1.6567614242882138, 0.4242557216512394, 0.0209183362783641],
             -17.278282433834345, 3.6560641679541455, 20.9343466017885),
            (drm_priors(drm_prior_ridge("mu", "x", 0)), :ML,
             [2.016666666665886, 0.562500000000117, -0.0524295490872212],
             -16.398107809383809, 0.0, 16.398107809383809),
        )
        for (priors, method, theta, ll, penalty, objective) in cases
            fit = drm(bf(@formula(y ~ x)), Gaussian(); data, priors)
            @test fit.converged
            @test fit.estim_method == method
            @test fit.theta ≈ theta atol=1e-6
            @test fit.loglik ≈ ll atol=1e-6
            @test fit.penalty.fixed_penalty ≈ penalty atol=1e-6
            @test fit.nll(fit.theta) ≈ objective atol=1e-8
        end
    end
end
