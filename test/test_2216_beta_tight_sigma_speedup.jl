# #2216: Speed up Beta random-slope fits with a tight sigma level without losing
# the better optima from #2154 (#2162).
using DRModels, Test, Random

@testset "#2216 Beta random-slope tight-sigma restart speedup" begin
    function tight_3re(seed; N = 150, ng = 50, nh = 15)
        rng = MersenneTwister(seed)
        g = repeat(string.("g", 1:ng), div(N, ng))
        h = repeat(string.("h", 1:nh), div(N, nh))
        x = randn(rng, N)
        ntight = max(15, div(N, 10))
        lev = [i <= ntight ? "a" : "b" for i in 1:N]
        y = [clamp(0.55 + 0.08 * randn(rng) + 0.02 * x[i], 0.01, 0.99) for i in 1:N]
        for i in 1:ntight
            y[i] = 0.5 + 1e-4 * randn(rng)
        end
        return (; y, x, g, h, lev)
    end

    f3 = bf(@formula(y ~ lev + x + (1 | g) + (0 + x | g) + (1 | h)), @formula(sigma ~ lev))

    # Three-RE tight-sigma fits match the pre-#2216 optima and stay self-consistent.
    @testset "3-RE tight-sigma optima preserved (seed $seed)" for (seed, ref_ll) in
            ((101, 267.929313), (102, 256.621543), (103, 275.843535))
        d = tight_3re(seed)
        r = drm(f3, DRModels.Beta(); data = d)
        @test r.converged
        @test r.loglik >= ref_ll - 1e-3
        @test r.nll.cold(r.theta) ≈ -r.loglik atol = 1e-6
    end

    # Allocation-ratio guard (time-independent, matching test_2154): warm-compiled
    # tight-sigma 3-RE fit stays well below the unscreened 12x1000-iter restart cost.
    @testset "bounded restart work on tight-sigma 3-RE fit" begin
        d = tight_3re(101)
        r = drm(f3, DRModels.Beta(); data = d)
        r.nll(r.theta)
        whole = @allocated drm(f3, DRModels.Beta(); data = d)
        one = @allocated r.nll(r.theta)
        @test whole < 15_000 * one
    end
end
