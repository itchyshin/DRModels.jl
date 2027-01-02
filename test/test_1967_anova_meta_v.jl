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

# A fit with a large response SD or an offset stores `obs[:mu]` with rounding, so the
# response cannot be matched bit for bit.
@testset "bootstrap anova accepts its own data when obs is rebuilt (#1967)" begin
    base = _fixture_1967()
    for s in (100.0, 1000.0)
        for seed in 1:6
            rng = MersenneTwister(seed)
            x = randn(rng, 50); z = randn(rng, 50)
            data = (; y = s .* (1 .+ 0.3 .* x .+ randn(rng, 50)), x, z)
            m0 = drm(bf(@formula(y ~ z), @formula(sigma ~ 1)), Gaussian(); data)
            m1 = drm(bf(@formula(y ~ z + x), @formula(sigma ~ 1)), Gaussian(); data)
            # `failed` counts unconverged refits, which some seeds have at any scale.
            t = anova(m0, m1; test = :bootstrap, nsim = 3, seed = 1, data)
            @test 0 < t.pvalue <= 1
        end
    end
    data = merge(base, (; o = 10 .* cos.(1:36)))
    data = merge(data, (; y = data.y .+ data.o))
    m0 = drm(bf(@formula(y ~ z + offset(o)), @formula(sigma ~ 1)), Gaussian(); data)
    m1 = drm(bf(@formula(y ~ z + x + offset(o)), @formula(sigma ~ 1)), Gaussian(); data)
    @test anova(m0, m1; test = :bootstrap, nsim = 3, seed = 1, data).failed == 0
end

@testset "bootstrap anova refuses data the fits did not use (#1967)" begin
    data = _fixture_1967()
    reduced = drm(bf(@formula(y ~ z + meta_V(v)), @formula(sigma ~ 1)), Gaussian(); data)
    full = drm(bf(@formula(y ~ z + x + meta_V(v)), @formula(sigma ~ 1)), Gaussian(); data)
    boot(d) = anova(reduced, full; test = :bootstrap, nsim = 3, seed = 1, data = d)
    @test_throws ArgumentError boot(merge(data, (; x = data.x[randperm(MersenneTwister(1), 36)])))
    @test_throws ArgumentError boot(merge(data, (; x = randn(MersenneTwister(2), 36))))
    @test_throws ArgumentError boot(merge(data, (; z = reverse(data.z))))
    @test_throws ArgumentError boot(merge(data, (; v = 25 .* data.v)))
    @test_throws ArgumentError boot(merge(data, (; v = fill(1e-8, 36))))
    @test_throws ArgumentError boot(merge(data, (; y = data.y .+ 1)))
    @test boot(data).failed == 0
end
