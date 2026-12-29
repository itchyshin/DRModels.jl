# test_2060_tnb2_boundary_status.jl -- DRModels.jl#2060.
# `TruncatedNegBinomial2()` with `(1 | g)` whose group SD collapses to zero. The optimiser finishes,
# but the interior-restart step (`_zi_re_restarts`) cleared `converged` because the covariance is NaN
# in the collapsed log-SD coordinate, so the status read `:not_converged` (drmTMB: `boundary`). The
# discarded restarts also repeated the singular-Hessian warning, once each.
#
# Data: every group holds the same covariate values and counts, so there is no between-group
# variation and the fitted SD must be zero. Deterministic (no RNG).
using DRModels, Test, Logging

function _d2060()
    x = [-1.5, -1.0, -0.6, -0.3, 0.0, 0.2, 0.5, 0.8, 1.1, 1.4, -0.8, 0.9]
    y = [1, 2, 1, 4, 2, 7, 1, 3, 12, 5, 2, 9]
    G = 20
    return (; y = repeat(y, G), x = repeat(x, G),
            g = repeat(["g$(k)" for k in 1:G], inner = length(y)))
end

@testset "#2060: collapsed (1 | g) SD in a zero-truncated NB2 fit is :boundary" begin
    d = _d2060()
    logger = Test.TestLogger(min_level = Logging.Warn)
    fit = with_logger(logger) do
        drm(bf(@formula(y ~ x + (1 | g))), TruncatedNegBinomial2(); data = d)
    end
    messages = [string(r.message) for r in logger.logs]

    @test fit.converged                                   # the optimiser did finish
    @test convergence_status(fit) === :boundary
    info = convergence_info(fit)
    @test info.optimizer_code == 0
    @test [(p.name, p.kind) for p in info.boundary_params] == [("g", :re_sd)]
    @test !is_converged(fit)

    # One warning for the returned fit; nothing from the restarts that were discarded.
    @test count(m -> occursin("numerically singular", m), messages) == 1
    @test count(m -> occursin("lower search bound", m), messages) ==
          (haskey(fit.scales, :cond_logsd_wall) ? 1 : 0)

    # A zero SD leaves the fixed-effects model.
    fixed = drm(bf(@formula(y ~ x)), TruncatedNegBinomial2(); data = d)
    @test loglikelihood(fit) ≈ loglikelihood(fixed) atol = 1e-6
end
