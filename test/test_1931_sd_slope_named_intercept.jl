# #1931: a random-slope column named `intercept` collides with the `:intercept`
# token used for the random intercept in `sd(g, coef(intercept)) ~ …`. On a
# correlated block `(1 + intercept | g)`, `members` contains `:intercept` twice,
# so `findfirst(==(:intercept), chosen)` silently bound `sd(g, coef(intercept)) ~ w`
# to BOTH the random intercept SD and the slope SD (8 parameters instead of 7).
# Refuse with a clear ArgumentError only when `sd()` targets the ambiguous name;
# models without an ambiguous `sd()` target (including `sd(h, coef(intercept)) ~ wh`
# on another grouping `h` with no colliding slope) must keep fitting.
using DRModels
using Test, Random

function _sim_slope_named_intercept_1931(seed; G = 24, H = 18, m = 10)
    rng = MersenneTwister(seed)
    n = G * m
    g = repeat(1:G, inner = m)
    h = rand(rng, 1:H, n)
    intercept = randn(rng, n)
    x = randn(rng, n)
    w_lvl = randn(rng, G)
    wh_lvl = randn(rng, H)
    u0 = 0.7 .* randn(rng, G)
    u1 = 0.5 .* randn(rng, G)
    v = [exp(-0.3 + 0.35 * wh_lvl[j]) * randn(rng) for j in 1:H]
    y = 0.2 .+ 0.6 .* intercept .+ u0[g] .+ u1[g] .* intercept .+ v[h] .+ 0.45 .* randn(rng, n)
    y_count = rand(rng, 0:6, n)
    return (; y, y_count, intercept, x, g = string.(g), h = string.(h),
            w = w_lvl[g], wh = wh_lvl[h])
end

@testset "#1931 slope column named `intercept` with `sd()`" begin
    d = _sim_slope_named_intercept_1931(1931)
    ctl = DRMControl(se = false)

    @testset "unambiguous models keep fitting" begin
        f_plain = @formula(y ~ intercept + (1 + intercept | g) + (1 | h))
        fit_plain = drm(bf(f_plain), Gaussian(); data = d, control = ctl)
        @test fit_plain isa DrmFit
        @test isfinite(loglik(fit_plain))
        @test length(coef(fit_plain)) == 7   # mu(2) + sigma(1) + g_sd(2) + recov(1) + h_sd(1)

        fit_h = drm(bf(f_plain, @formula(sd(h, coef(intercept)) ~ wh)), Gaussian();
                    data = d, control = ctl)
        @test fit_h isa DrmFit
        @test isfinite(loglik(fit_h))
        @test length(coef(fit_h)) == 8       # mu(2) + sigma(1) + g_sd(2) + recov(1) + h_sd(2)
    end

    @testset "ambiguous sd(g, coef(intercept)) throws ArgumentError" begin
        f_q2 = bf(@formula(y ~ intercept + (1 + intercept | g)),
                  @formula(sd(g, coef(intercept)) ~ w))
        @test_throws ArgumentError drm(f_q2, Gaussian(); data = d, control = ctl)
        @test_throws "ambiguous `sd(g, coef(intercept))`" drm(f_q2, Gaussian(); data = d, control = ctl)
        @test_throws "Rename the slope column" drm(f_q2, Gaussian(); data = d, control = ctl)

        f_crossed = bf(@formula(y ~ intercept + (1 + intercept | g) + (1 | h)),
                       @formula(sd(g, coef(intercept)) ~ w))
        @test_throws ArgumentError drm(f_crossed, Gaussian(); data = d, control = ctl)
        @test_throws "ambiguous `sd(g, coef(intercept))`" drm(f_crossed, Gaussian(); data = d, control = ctl)

        f_q3 = bf(@formula(y ~ intercept + x + (1 + intercept + x | g)),
                  @formula(sd(g, coef(intercept)) ~ w))
        @test_throws ArgumentError drm(f_q3, Gaussian(); data = d, control = ctl)
        @test_throws "ambiguous `sd(g, coef(intercept))`" drm(f_q3, Gaussian(); data = d, control = ctl)

        f_pois = bf(@formula(y_count ~ intercept + (1 + intercept | g)),
                    @formula(sd(g, coef(intercept)) ~ w))
        @test_throws ArgumentError drm(f_pois, Poisson(); data = d, control = ctl)
        @test_throws "ambiguous `sd(g, coef(intercept))`" drm(f_pois, Poisson(); data = d, control = ctl)
    end
end
