# `update()` replayed the seed fit's `marginal` on a formula with no random effect left for
# it to integrate, and the family's route refused it. The option is now dropped there.
using DRModels, Random, Test

@testset "update() drops a marginal that no longer applies" begin
    rng = MersenneTwister(5)
    n = 120
    g = repeat(1:12, 10)
    x = randn(rng, n)
    u = 0.6 .* randn(rng, 12)
    d = (; g, x, real = randn(rng, n) .* exp.(0.5 .* u[g]), count = rand(rng, 0:4, n),
         pos = exp.(randn(rng, n) .+ u[g]))
    same(a, b) = loglik(a) == loglik(b) && coef(a) == coef(b) && a.marginal === b.marginal

    @testset "Gaussian sigma ~ (1 | g), $m" for m in (:Laplace, :AGHQ)
        seed_form = bf(@formula(real ~ x), @formula(sigma ~ 1 + (1 | g)))
        seed = drm(seed_form, Gaussian(); data = d, marginal = m)
        for form in (bf(@formula(real ~ x)), bf(@formula(real ~ x), @formula(sigma ~ x)),
                     bf(@formula(real ~ x + (1 | g))))
            @test same(update(seed, form; data = d), drm(form, Gaussian(); data = d))
        end
        # Still replayed while `sigma` keeps its random intercept.
        kept = bf(@formula(real ~ 1), @formula(sigma ~ 1 + (1 | g)))
        @test update(seed, kept; data = d).marginal === m
        # An explicit request is passed on, and refused as before.
        @test_throws ArgumentError update(seed, bf(@formula(real ~ x)); data = d, marginal = m)
    end

    @testset "$(nameof(typeof(fam))) (1 | g), $m" for (fam, m, form, reduced) in (
            (Poisson(), :Laplace, bf(@formula(count ~ x + (1 | g))), bf(@formula(count ~ x))),
            (Poisson(), :AGHQ, bf(@formula(count ~ x + (1 | g))), bf(@formula(count ~ x))),
            (Poisson(), :VA, bf(@formula(count ~ x + (1 | g))), bf(@formula(count ~ x))),
            (Gamma(), :Laplace, bf(@formula(pos ~ x + (1 | g))), bf(@formula(pos ~ x))))
        seed = drm(form, fam; data = d, marginal = m)
        @test seed.marginal === m
        @test same(update(seed, reduced; data = d), drm(reduced, fam; data = d))
        @test update(seed, form; data = d).marginal === m
    end
end
