using DRModels
using Test

@testset "AICc checks the fit before the small-sample cutoff" begin
    # Keep a real Gaussian objective and change only the reported fit state.
    function with_state(fit; changes...)
        fields = (get(changes, key, getfield(fit, key)) for key in fieldnames(typeof(fit)))
        return DRModels.DrmFit(fields...)
    end

    for n in 3:5
        data = (; x = collect(1.0:n), y = [1.0, -1.0, 0.5, 2.0, -0.5][1:n])
        fit = drm(bf(@formula(y ~ 1 + x), @formula(sigma ~ 1)), Gaussian(); data)
        @test dof(fit) == 3
        @test nobs(fit) == n
        expected = n <= 4 ? Inf : -2 * fit.loglik + 6 + 24
        @test (@test_logs aicc(fit)) == expected

        unfinished = with_state(fit; converged = false)
        value = @test_logs (:warn, r"convergence_status = not_converged") aicc(unfinished)
        @test value == expected

        restricted = with_state(fit; estim_method = :REML, reml_loglik = fit.loglik)
        value = @test_logs (:warn, r"REML.*fixed-effect") aicc(restricted)
        @test value == expected

        penalized = with_state(fit; estim_method = :MAP, penalty = (; lambda = 1.0))
        @test_throws ArgumentError aicc(penalized)
        @test_throws ArgumentError aicc(with_state(fit; marginal = :VA))
        @test isnan(@test_logs (:warn, r"degenerate") aicc(with_state(fit; failed = true)))
    end
end
