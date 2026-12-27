# W16X-3: the mixed-family Poisson bootstrap sampler clamped eta at +-20 while the
# likelihood (_mf_obs_ll) and drmTMB clamp at +-30, so draws at 20 < eta <= 30 did not
# follow the fitted law.
using DRModels, Test, Random, Statistics

@testset "W16X-3 mixed-family Poisson sampler uses the +-30 eta clamp" begin
    rng = MersenneTwister(20261215)
    for η in (24.0, 28.0)
        λ = exp(η)
        draws = [DRModels._mf_rand(DRModels.Poisson(), η, 1.0, 1.0, rng) for _ in 1:2000]
        @test all(isfinite, draws)
        @test abs(mean(draws) - λ) < 6 * sqrt(λ / length(draws))
    end
    # beyond the clamp the rate is capped at exp(30)
    big = [DRModels._mf_rand(DRModels.Poisson(), 40.0, 1.0, 1.0, rng) for _ in 1:2000]
    @test abs(mean(big) - exp(30.0)) < 6 * sqrt(exp(30.0) / length(big))
    # inside +-20 nothing changes: the small-rate stream is the same as before
    r1 = MersenneTwister(7); r2 = MersenneTwister(7)
    a = [DRModels._mf_rand(DRModels.Poisson(), log(3.0), 1.0, 1.0, r1) for _ in 1:50]
    function knuth(rng, λ)
        L = exp(-λ); k = 0; p = 1.0
        while true
            k += 1; p *= rand(rng); p <= L && return Float64(k - 1)
        end
    end
    @test a == [knuth(r2, 3.0) for _ in 1:50]
end
