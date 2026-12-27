# refs #1977 — fixed-effect binomial prior fits retain native optimizer stopping codes.

using Test, DRModels, Logging

@testset "binomial fixed-effect prior native optimizer code" begin
    dat = (y = [0, 1, 0, 1, 0, 1], x = [-1., -0.5, 0., 0.5, 1., 1.5])
    zero = drm_priors(drm_prior_ridge(dpar = "mu", coef = "x", lambda = 0))
    plain, zerofit = with_logger(NullLogger()) do
        (drm(bf(@formula(y ~ x)), Binomial(); data = dat),
         drm(bf(@formula(y ~ x)), Binomial(); data = dat, priors = zero))
    end
    for fit in (plain, zerofit)
        term = get(fit.formula.schema_cache[], :__optim_termination__, nothing)
        @test term !== nothing && term.code == 0
        info = convergence_info(fit; optimizer = :native)
        @test info.optimizer_code == 0
        @test ismissing(info.optimizer_message)
    end
    bad = with_logger(NullLogger()) do
        drm(bf(@formula(y ~ x)), Binomial(); data = dat,
            control = DRMControl(start = [50., -50.], maxit = 3))
    end
    bad_prior = with_logger(NullLogger()) do
        drm(bf(@formula(y ~ x)), Binomial(); data = dat, priors = zero,
            control = DRMControl(start = [50., -50.], maxit = 3))
    end
    @test !bad.converged && !bad_prior.converged
    for fit in (bad, bad_prior)
        term = get(fit.formula.schema_cache[], :__optim_termination__, nothing)
        @test term !== nothing && term.code == 1
        info = convergence_info(fit; optimizer = :native)
        @test info.optimizer_code == 1
        @test ismissing(info.optimizer_message)
    end
end