# Refs #1002: `lrt_boundary` warns when `q` does not match the variance components that differ.
using DRModels
using Test, Random, Logging

@testset "lrt_boundary q against the variance components (#1002)" begin
    rng = MersenneTwister(1002)
    g = repeat(1:20, inner = 10); h = repeat(1:10, outer = 20)
    x = randn(rng, 200)
    y = 0.2 .+ 0.3 .* x .+ 0.6 .* randn(rng, 20)[g] .+ 0.5 .* randn(rng, 10)[h] .+ randn(rng, 200)
    data = (; y, x, g, h)
    fit(f) = drm(f, Gaussian(); data)
    both = fit(bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1)))
    one = fit(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)))
    none = fit(bf(@formula(y ~ x), @formula(sigma ~ 1)))
    mean_only = fit(bf(@formula(y ~ 1), @formula(sigma ~ 1)))

    # two SDs dropped, q = 1; one SD and one slope dropped, q = 2; no SD dropped
    @test_logs (:warn, r"differ by 2 variance") match_mode = :any lrt_boundary(both, none)
    @test_logs (:warn, r"differ by 0 variance") match_mode = :any lrt_boundary(none, mean_only)
    slope_and_re = fit(bf(@formula(y ~ 1), @formula(sigma ~ 1)))
    @test_logs (:warn, r"differ by 1 variance") match_mode = :any lrt_boundary(one, slope_and_re; q = 2)

    # matching q stays silent, and the returned values do not depend on the check
    @test_logs min_level = Logging.Warn lrt_boundary(both, none; q = 2)
    @test_logs min_level = Logging.Warn lrt_boundary(both, one)
    @test_logs min_level = Logging.Warn lrt_boundary(one, none)
    t = with_logger(() -> lrt_boundary(both, none), NullLogger())
    @test t.q == 1
    @test t.statistic == 2 * (loglik(both) - loglik(none))
end
