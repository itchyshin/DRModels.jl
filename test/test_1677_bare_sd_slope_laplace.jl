# #1677: a bare `sd(g) ~ …` target (no `coef(·)`) was refused on the routes built
# from independent random-effect terms whenever the grouping's only term was a
# slope, `(0 + x | g)`. The single-term `marginal = :LA` SD routes accept that
# spelling and bind it to the term's own coefficient, so the same model fitted
# under `marginal = :LA` and refused under `marginal = :Laplace` — which is the
# route users reach for when they want the TMB-convention number. The refusal
# message ("names a coefficient that is not a random-effect term") also pointed
# at the user's formula rather than at the gap.
#
# The binding rule is now shared (`DRModels._sd_target_binds`): a bare target
# names the intercept when the grouping carries one, and otherwise the
# grouping's only random-effect coefficient. A grouping carrying two or more
# terms is refused (drmTMB#2018; it used to bind silently to the intercept).
#
# These tests pin spelling-equivalence, not the integration rule: `:LA`
# (adaptive GHQ) and `:Laplace` legitimately report different logLik for the
# same fit, which is what #1677 observed against drmTMB.
using DRModels
using Test, Random, LinearAlgebra
import Distributions

function _sim_beta_1677(seed; G = 30, m = 10, phi = 8.0, b0 = 0.2, b1 = 0.5)
    rng = MersenneTwister(seed)
    n = G * m
    g = repeat(1:G, inner = m)
    x = randn(rng, n)
    z = randn(rng, n)
    xg = randn(rng, G)
    u = [exp(-0.7 + 0.3 * xg[j]) * randn(rng) for j in 1:G]
    mu = 1 ./ (1 .+ exp.(-(b0 .+ b1 .* x .+ u[g] .* x)))
    y = [rand(rng, Distributions.Beta(mi * phi, (1 - mi) * phi)) for mi in mu]
    return (; y = clamp.(y, 1e-6, 1 - 1e-6), x, z, g = string.(g), x_g = xg[g])
end

@testset "#1677 bare `sd(g) ~ …` on a slope-only term" begin
    d = _sim_beta_1677(1677)

    @testset "Beta `(0 + x | g)`: the spelling does not change the fit" begin
        for marg in (:LA, :Laplace)
            bare = drm(bf(@formula(y ~ x + (0 + x | g)), @formula(sd(g) ~ x_g)),
                       DRModels.Beta(); data = d, marginal = marg, se = false)
            named = drm(bf(@formula(y ~ x + (0 + x | g)), @formula(sd(g, coef(x)) ~ x_g)),
                        DRModels.Beta(); data = d, marginal = marg, se = false)
            @test is_converged(bare) && is_converged(named)
            @test loglik(bare) ≈ loglik(named) atol = 1e-8
            @test coef(bare, :mu) ≈ coef(named, :mu) atol = 1e-8
            @test coef(bare, :sigma) ≈ coef(named, :sigma) atol = 1e-8
        end
    end

    @testset "a grouping with two terms: bare refused (drmTMB#2018), explicit intercept fits" begin
        f_bare = bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sd(g) ~ x_g))
        f_int = bf(@formula(y ~ x + (1 | g) + (0 + x | g)),
                   @formula(sd(g, coef(intercept)) ~ x_g))
        @test_throws r"ambiguous `sd\(g\)` target.*intercept, x" drm(
            f_bare, DRModels.Beta(); data = d, marginal = :Laplace, se = false)
        named = drm(f_int, DRModels.Beta(); data = d, marginal = :Laplace, se = false)
        @test is_converged(named)
        @test isfinite(loglik(named))
    end

    @testset "a target naming a coefficient with no term is still refused" begin
        @test_throws r"names a coefficient that is not a random-effect term" drm(
            bf(@formula(y ~ x + (1 | g) + (0 + x | g)), @formula(sd(g, coef(z)) ~ x_g)),
            DRModels.Beta(); data = d, marginal = :Laplace, se = false)
    end
end

function _sim_gauss_1677(seed; G = 25, H = 20, m = 8)
    rng = MersenneTwister(seed)
    n = G * m
    g = repeat(1:G, inner = m)
    h = rand(rng, 1:H, n)
    x = randn(rng, n)
    zh = randn(rng, H)
    u = 0.5 .* randn(rng, G)
    v = [exp(-0.5 + 0.3 * zh[j]) * randn(rng) for j in 1:H]
    y = 0.3 .+ 0.5 .* x .+ u[g] .+ v[h] .* x .+ 0.4 .* randn(rng, n)
    return (; y, x, g = string.(g), h = string.(h), z_h = zh[h])
end

@testset "#1677 bare `sd(h) ~ …` on a crossed slope-only term (Gaussian)" begin
    d = _sim_gauss_1677(1678)
    ctl = DRMControl(se = false)
    bare = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | h)), @formula(sd(h) ~ z_h)),
               Gaussian(); data = d, control = ctl)
    named = drm(bf(@formula(y ~ x + (1 | g) + (0 + x | h)),
                   @formula(sd(h, coef(x)) ~ z_h)), Gaussian(); data = d, control = ctl)
    @test is_converged(bare) && is_converged(named)
    @test loglik(bare) ≈ loglik(named) atol = 1e-8
    @test coef(bare, :mu) ≈ coef(named, :mu) atol = 1e-8
end

# Edges of the shared bare-target binding `_sd_target_binds`: the cases where a bare or
# named `sd()` target must NOT bind (refused, never silently attached to another term).
@testset "#1677 bare `sd(g) ~ …` binding edges still refuse" begin
    d = _sim_beta_1677(1677)
    nore = r"names a coefficient that is not a random-effect term"
    bfit(fm) = drm(fm, DRModels.Beta(); data = d, marginal = :Laplace, se = false)
    # two slope-only terms on one grouping: a bare target is ambiguous (drmTMB#2018)
    @test_throws r"ambiguous `sd\(g\)` target" bfit(bf(@formula(y ~ x + z + (0 + x | g) + (0 + z | g)), @formula(sd(g) ~ x_g)))
    # a named coefficient with no term on a slope-only grouping, including the intercept
    @test_throws nore bfit(bf(@formula(y ~ x + (0 + x | g)), @formula(sd(g, coef(z)) ~ x_g)))
    @test_throws nore bfit(bf(@formula(y ~ x + (0 + x | g)), @formula(sd(g, coef(intercept)) ~ x_g)))
    # a target on a grouping that carries no random-effect term
    @test_throws nore bfit(bf(@formula(y ~ x + (0 + x | g)), @formula(sd(zz) ~ x_g)))

    # Gaussian crossed route: the same two refusals
    dg = _sim_gauss_1677(1678)
    ctl = DRMControl(se = false)
    gfit(fm) = drm(fm, Gaussian(); data = dg, control = ctl)
    @test_throws r"ambiguous `sd\(h\)` target" gfit(bf(@formula(y ~ x + (1 | g) + (0 + x | h) + (0 + z_h | h)), @formula(sd(h) ~ z_h)))
    @test_throws nore gfit(bf(@formula(y ~ x + (1 | g) + (0 + x | h)), @formula(sd(h, coef(intercept)) ~ z_h)))
end
