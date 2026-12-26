using DRModels
using Test

# #1769: a failed fit is marked by the failure value of the objective and carried in
# `fit.failed`. A valid log-likelihood is not a failure for being large.
@testset "failed-fit flag, not the size of the log-likelihood (#1769)" begin
    @testset "issue example" begin
        ll = -2e15 * log(2)
        @test !DRModels._loglik_is_sentinel(ll)
        @test DRModels._report_converged(true, ll, [0.0])
    end

    @testset "two equally weighted Bernoulli outcomes" begin
        # The intercept MLE is 0 and logLik = -2 w log(2), which passes -1e15 at w = 1e15.
        fit(w) = drm(bf(@formula(y ~ 1)), Binomial(); data = (; y = [0.0, 1.0]), weights = [w, w])
        f = fit(1e15)
        @test f.loglik < -1e15
        @test f.loglik ≈ -2e15 * log(2) rtol = 1e-12
        @test abs(only(f.theta)) < 1e-8
        @test !f.failed
        @test f.converged
        @test convergence_status(f) === convergence_status(fit(1e6))
        @test @test_logs(loglik(f)) == f.loglik        # no warning, not NaN
    end

    @testset "failure values still fail, whatever the optimiser said" begin
        y = [0.2, -0.1]
        mk(ll, conv) = DrmFit(Gaussian(), [:mu => 1:1], [:mu => ["(Intercept)"]],
                              [0.3], [1.0;;], ll, 2, conv,
                              Dict(:mu => y), Dict(:mu => y), Dict(:sigma => ones(2)))
        for ll in (-1e18, -floatmax(Float64), -Inf, NaN)
            @test mk(ll, true).failed
            @test !mk(ll, true).converged
        end
        @test mk(3.6e76, false).failed                 # runaway value, not converged
        @test !mk(-4.0, false).failed
        # The flag survives a rebuild of the fit.
        g = DRModels._withformula(mk(-1e18, true), nothing)
        @test g.failed && !g.converged
    end
end
