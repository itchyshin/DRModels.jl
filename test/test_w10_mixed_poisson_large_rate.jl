using DRModels
using Test, Random, Statistics

@testset "fit_mixed_family Poisson bootstrap sampler at large rates (W10D-05-F1)" begin
    rng = MersenneTwister(20261213)
    for λ in (2000.0, 50000.0)
        draws = [DRModels._mf_rand(DRModels.Poisson(), log(λ), 1.0, 1.0, rng) for _ in 1:2000]
        @test all(isfinite, draws)
        @test all(d -> d >= 0 && d == round(d), draws)
        # Mean within 6 Monte Carlo SEs of λ (the old product sampler gave ~745).
        @test abs(mean(draws) - λ) < 6 * sqrt(λ / length(draws))
        @test var(draws) > 0.5 * λ
    end
    # Small rates keep the existing stream (same draws as before the fix).
    r1 = MersenneTwister(7); r2 = MersenneTwister(7)
    a = [DRModels._mf_rand(DRModels.Poisson(), log(3.0), 1.0, 1.0, r1) for _ in 1:50]
    function knuth(rng, λ)
        L = exp(-λ); k = 0; p = 1.0
        while true
            k += 1; p *= rand(rng); p <= L && return Float64(k - 1)
        end
    end
    b = [knuth(r2, 3.0) for _ in 1:50]
    @test a == b
end
