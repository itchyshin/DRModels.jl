# Twin gap follow-up to #1545 / PR #1547: `check_drm(fit).ok` must be false when
# `convergence_status` is `:degenerate` for every family, not only Gaussian.
using DRModels
using Test, Random, Logging

function _assert_degenerate_not_ok(Fam, data)
    fit = with_logger(Logging.NullLogger()) do
        drm(bf(@formula(y ~ x + (1 | g))), Fam(); data)
    end
    r = with_logger(Logging.NullLogger()) do
        check_drm(fit)
    end
    @test fit.converged
    @test DRModels._converged_nondegenerate(fit)
    @test r.convergence_status === :degenerate
    @test !r.converged
    @test !r.ok
    @test r.ok == r.converged
    return fit, r
end

@testset "#1128 check_drm ok false for :degenerate non-Gaussian families" begin
    @testset "LogNormal (1|g), one obs per group — inflated SE" begin
        Random.seed!(20261128)
        data = (; y = exp.(randn(10)), x = randn(10), g = collect(1:10))
        _assert_degenerate_not_ok(LogNormal, data)
    end
end