# #1687: the Gaussian correlated-block route `_drm_gaussian_corr_crossed` keeps its own
# matcher for the independent terms beside a block, and it bound a bare `sd(h) ~ …`
# (no `coef(·)`) to an intercept-only term. `(1 + x | g) + (0 + z | h)` with `sd(h) ~ z_h`
# was refused ("names no random-effect term") while `sd(h, coef(z)) ~ z_h` fitted (#1677
# fixed the sibling sites). A bare target now names a slope-only term when its grouping
# carries no other term, counted across the correlated blocks and the independent terms.
# A bare target on a grouping with two or more coefficients is refused and must name one
# (drmTMB#2018), as is a bare target on a block's grouping.
using DRModels
using Test, Random

function _sim_corr_crossed_1687(seed; G = 20, H = 18, m = 8)
    rng = MersenneTwister(seed)
    n = G * m
    g = repeat(1:G, inner = m)
    h = rand(rng, 1:H, n)
    x = randn(rng, n); z = randn(rng, n); zh = randn(rng, H)
    u0 = 0.5 .* randn(rng, G); u1 = 0.3 .* randn(rng, G)
    v = [exp(-0.4 + 0.3 * zh[j]) * randn(rng) for j in 1:H]
    y = 0.3 .+ 0.5 .* x .+ u0[g] .+ u1[g] .* x .+ v[h] .* z .+ 0.4 .* randn(rng, n)
    return (; y, x, z, g = string.(g), h = string.(h), z_h = zh[h])
end

@testset "#1687 bare `sd(h) ~ …` on a slope-only term beside a correlated block" begin
    d = _sim_corr_crossed_1687(99)
    ctl = DRMControl(se = false)
    mean_f = @formula(y ~ x + (1 + x | g) + (0 + z | h))

    @testset "bare and coef() spellings give the same fit" begin
        bare = drm(bf(mean_f, @formula(sd(h) ~ z_h)), Gaussian(); data = d, control = ctl)
        named = drm(bf(mean_f, @formula(sd(h, coef(z)) ~ z_h)), Gaussian(); data = d, control = ctl)
        @test is_converged(bare) && is_converged(named)
        @test loglik(bare) ≈ loglik(named) atol = 1e-8
        @test coef(bare, :mu) ≈ coef(named, :mu) atol = 1e-8
        @test coef(bare, :sigma) ≈ coef(named, :sigma) atol = 1e-8
    end

    @testset "a bare target on the block's grouping is still refused" begin
        # `z_h` varies within `g`, so with it an accepted bare target would still throw an
        # ArgumentError ("sd() predictors must be constant within each group") and the test
        # could not tell the two apart. `z_g` is constant within `g`: the named spelling fits
        # with it, so the bare one can only fail on the target itself, and the message is pinned.
        dg = merge(d, (; z_g = sin.(parse.(Float64, d.g))))
        refused = "target on the correlated block must name one of its coefficients"
        @test_throws ArgumentError drm(bf(mean_f, @formula(sd(g) ~ z_g)), Gaussian();
                                       data = dg, control = ctl)
        @test_throws refused drm(bf(mean_f, @formula(sd(g) ~ z_g)), Gaussian();
                                 data = dg, control = ctl)
        @test_throws refused drm(bf(mean_f, @formula(sd(g) ~ z_h)), Gaussian();
                                 data = d, control = ctl)
        named = drm(bf(mean_f, @formula(sd(g, coef(intercept)) ~ z_g)), Gaussian();
                    data = dg, control = ctl)
        @test isfinite(loglik(named))
    end

    @testset "a bare target on a grouping with two terms is refused as ambiguous" begin
        two = @formula(y ~ x + (1 + x | g) + (1 | h) + (0 + z | h))
        @test_throws "ambiguous `sd(h)` target" drm(bf(two, @formula(sd(h) ~ z_h)), Gaussian();
                                                    data = d, control = ctl)
        named = drm(bf(two, @formula(sd(h, coef(intercept)) ~ z_h)), Gaussian();
                    data = d, control = ctl)
        @test isfinite(loglik(named))
    end
end
