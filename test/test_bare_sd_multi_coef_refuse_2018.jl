# drmTMB#2018 (decision D10): a bare `sd(h) ~ …` on a grouping with two or more
# random-effect coefficients, e.g. `(1 | h) + (0 + x | h)`, is ambiguous. drmTMB aborts;
# DRModels.jl used to bind it silently to the intercept. It now refuses, naming the group,
# its coefficients and the explicit spellings. The explicit `coef(intercept)` / `coef(x)`
# spellings and a bare target on a single-coefficient grouping are unchanged.
using DRModels
using Test, Random
import Distributions

function _sim_2018(seed; G = 25, H = 20, m = 8)
    rng = MersenneTwister(seed)
    n = G * m
    g = repeat(1:G, inner = m)
    h = rand(rng, 1:H, n)
    x = randn(rng, n)
    zh = randn(rng, H)
    u = 0.5 .* randn(rng, G)
    v = [exp(-0.5 + 0.3 * zh[j]) * randn(rng) for j in 1:H]
    s = 0.4 .* randn(rng, H)
    y = 0.3 .+ 0.5 .* x .+ u[g] .+ s[h] .+ v[h] .* x .+ 0.4 .* randn(rng, n)
    return (; y, x, g = string.(g), h = string.(h), z_h = zh[h])
end

@testset "#2018 bare sd(h) with two coefficients on h (Gaussian crossed route)" begin
    d = _sim_2018(2018)
    ctl = DRMControl(se = false)
    fit(fm) = drm(fm, Gaussian(); data = d, control = ctl)
    two = @formula(y ~ x + (1 | g) + (1 | h) + (0 + x | h))
    @test_throws r"ambiguous `sd\(h\)` target.*coefficients: intercept, x.*sd\(h, coef\(intercept\)\).*sd\(h, coef\(x\)\)" fit(
        bf(two, @formula(sd(h) ~ z_h)))
    # explicit spellings fit
    for c in (:intercept, :x)
        sdf = c === :intercept ? @formula(sd(h, coef(intercept)) ~ z_h) : @formula(sd(h, coef(x)) ~ z_h)
        m = fit(bf(two, sdf))
        @test is_converged(m)
        @test isfinite(loglik(m))
    end
    # single-coefficient grouping: bare still binds to that coefficient
    one = @formula(y ~ x + (1 | g) + (0 + x | h))
    bare = fit(bf(one, @formula(sd(h) ~ z_h)))
    named = fit(bf(one, @formula(sd(h, coef(x)) ~ z_h)))
    @test loglik(bare) ≈ loglik(named) atol = 1e-8
end

@testset "#2018 bare sd(g) with two coefficients on g (Beta Laplace route)" begin
    rng = MersenneTwister(2019)
    G, m = 30, 10
    n = G * m
    g = repeat(1:G, inner = m)
    x = randn(rng, n)
    xg = randn(rng, G)
    u = 0.4 .* randn(rng, G); v = [exp(-0.7 + 0.3 * xg[j]) * randn(rng) for j in 1:G]
    mu = 1 ./ (1 .+ exp.(-(0.2 .+ 0.5 .* x .+ u[g] .+ v[g] .* x)))
    y = [rand(rng, Distributions.Beta(mi * 8, (1 - mi) * 8)) for mi in mu]
    d = (; y = clamp.(y, 1e-6, 1 - 1e-6), x, g = string.(g), x_g = xg[g])
    fit(fm) = drm(fm, DRModels.Beta(); data = d, marginal = :Laplace, se = false)
    two = @formula(y ~ x + (1 | g) + (0 + x | g))
    @test_throws ArgumentError fit(bf(two, @formula(sd(g) ~ x_g)))
    @test is_converged(fit(bf(two, @formula(sd(g, coef(intercept)) ~ x_g))))
end

@testset "#2018 bare sd(h) with two coefficients on h beside a correlated block" begin
    d = _sim_2018(2020)
    ctl = DRMControl(se = false)
    fit(fm) = drm(fm, Gaussian(); data = d, control = ctl)
    form = @formula(y ~ x + (1 + x | g) + (1 | h) + (0 + x | h))
    @test_throws r"ambiguous `sd\(h\)` target.*coefficients: intercept, x" fit(
        bf(form, @formula(sd(h) ~ z_h)))
    m = fit(bf(form, @formula(sd(h, coef(intercept)) ~ z_h)))
    @test is_converged(m)
    @test isfinite(loglik(m))
    # correlated block g also refuses bare sd(g)
    @test_throws ArgumentError fit(bf(form, @formula(sd(g) ~ z_h)))
end
