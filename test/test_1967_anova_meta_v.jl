# #1967: bootstrap ANOVA for fixed-effect Gaussian fits with known sampling
# variances (`meta_V`). Fixture and reference values are drmTMB 99bb72f6.
using DRModels
using Test, Random
using Statistics: std

function _fixture_1967()
    i = collect(1:36)
    x = repeat(collect(range(-1, 1; length = 6)), 6)
    z = sin.(i ./ 3)
    v = 0.04 .+ 0.026 .* i
    y = 0.4 .+ 0.16 .* x .+ 0.05 .* z .+ sqrt.(0.2 .+ v) .* (sin.(i) .+ cos.(i ./ 3))
    return (; y, x, z, v)
end

@testset "bootstrap anova with meta_V known variances (#1967)" begin
    data = _fixture_1967()
    reduced = drm(bf(@formula(y ~ z + meta_V(v)), @formula(sigma ~ 1)), Gaussian(); data)
    full = drm(bf(@formula(y ~ z + x + meta_V(v)), @formula(sigma ~ 1)), Gaussian(); data)

    t = anova(reduced, full; test = :bootstrap, nsim = 13, seed = 71, data)
    @test t.statistic ≈ 9.78799140425 atol = 1e-6
    @test t.dof == 1
    @test t.pvalue == 1 / 14
    @test (t.nsim, t.seed, t.failed) == (13, 71, 0)
    @test lrtest(reduced, full; test = :bootstrap, nsim = 13, seed = 71, data) == t
    @test anova(reduced, full; test = "bootstrap", nsim = 13, seed = 71, data) == t

    # The default reference is unchanged.
    @test anova(reduced, full) == lrtest(reduced, full)
    @test keys(anova(reduced, full)) == (:statistic, :dof, :pvalue)

    # Draws use the total observation SD, sqrt(v + sigma^2), not sigma alone.
    Y = simulate(reduced; nsim = 4000, rng = MersenneTwister(1))
    total = reduced.scales[:sigma]
    @test all(total .> sqrt.(data.v))
    @test all(isapprox.(vec(std(Y; dims = 2)), total; rtol = 0.06))

    boot(; kw...) = anova(reduced, full; test = :bootstrap, nsim = 3, seed = 1, kw...)
    @test_throws ArgumentError boot()                                  # no data
    @test_throws ArgumentError boot(data = merge(data, (; y = reverse(data.y))))
    @test_throws ArgumentError anova(reduced, full; test = :nope)
    @test_throws ArgumentError anova(reduced, full; test = :bootstrap, nsim = 0, data)
    @test_throws ArgumentError anova(reduced, full; test = :bootstrap, mixture = true, data)
end

@testset "bootstrap anova without meta_V, and unsupported fits (#1967)" begin
    data = merge(_fixture_1967(), (; g = repeat(1:6; inner = 6)))
    m0 = drm(bf(@formula(y ~ z), @formula(sigma ~ 1)), Gaussian(); data)
    m1 = drm(bf(@formula(y ~ z + x), @formula(sigma ~ 1)), Gaussian(); data)
    t = anova(m0, m1; test = :bootstrap, nsim = 9, seed = 3, data)
    @test t.failed == 0
    @test 1 / 10 <= t.pvalue <= 1

    re = drm(bf(@formula(y ~ z + x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data)
    err = try
        anova(m0, re; test = :bootstrap, nsim = 3, seed = 1, data)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("fixed-effect Gaussian", err.msg)
end
