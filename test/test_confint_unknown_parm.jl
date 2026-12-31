# `confint(fit; parm = :nothere)` returned an empty vector. A name the fit does not have is
# now an error that lists the available parameters, as drmTMB does.
using DRModels
using Test, Random

@testset "confint and profile_result refuse an unknown parm" begin
    rng = MersenneTwister(12)
    n = 60
    g = repeat(1:12, 5)
    x = randn(rng, n)
    d = (; x, g, y = 0.3 .+ 0.5 .* x .+ (0.7 .* randn(rng, 12))[g] .+ randn(rng, n))
    fit = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data = d)
    for call in (p -> confint(fit; parm = p), p -> confint(fit; method = :profile, parm = p),
                 p -> profile_result(fit; parm = p))
        @test_throws ArgumentError call(:nothere)
        @test_throws "no parameter `:nothere`. Available parameters: :mu, :sigma, :resd" call(:nothere)
        # Also beside a known name, and with a coefficient.
        @test_throws "no parameter `:nothere`" call([:mu, :nothere])
        @test_throws "no parameter `:nothere`" call(:nothere => "x")
        @test_throws "Available in that block" call(:mu => "z")
        @test_throws "parm must be nothing, a Symbol" call("mu")
        @test_throws "parm must be nothing, a Symbol" call(["mu"])
        # An empty list selected nothing and returned an empty result without a message.
        @test_throws "`parm` is an empty list" call(Symbol[])
        @test_throws "`parm` is an empty list" call([])
    end
    # The call the message suggests works.
    msg = try confint(fit; parm = :nothere) catch e; sprint(showerror, e) end
    @test occursin("parm = :mu => \"x\"", msg)
    @test [r.coef for r in confint(fit; parm = :mu => "x")] == ["x"]

    @test [r.param for r in confint(fit; parm = [:sigma, :resd])] == [:sigma, :resd]
    @test length(confint(fit)) == 4
    @test DRModels._present_blocks(fit, [:resd_sigma, :resd, :resd_mu]) == [:resd]

    # A Gaussian fit with phylo() on sigma and `profile_ci = true` answers from stored rows.
    # That branch filtered by `parm` before the name was checked, so an unknown name gave an
    # empty result, and so did a block the fit has but that has no stored row.
    @testset "stored profile rows" begin
        g16 = repeat(1:16, 10)
        x16 = randn(rng, 160)
        d16 = (; g = g16, x = x16, y = x16 .+ (0.6 .* randn(rng, 16))[g16] .+ randn(rng, 160))
        stored = drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + phylo(1 | g))), Gaussian();
                     data = d16, tree = random_balanced_tree(16; branch_length = 0.2),
                     profile_ci = true)
        for call in (p -> profile_result(stored; parm = p).ci,
                     p -> confint(stored; method = :profile, parm = p))
            @test_throws "no parameter `:nothere`" call(:nothere)
            @test_throws "no parameter `:nothere`" call([:resd_sigma, :nothere])
            @test_throws "no parameter `:nothere`" call(:nothere => "x")
            @test_throws "Available in that block" call(:resd_sigma => "zzz")
            @test_throws "profile intervals only for :resd_sigma" call(:mu)
            @test_throws "none is available for :mu" call([:resd_sigma, :mu])
            @test_throws "none is available for :mu => \"x\"" call(:mu => "x")
            @test_throws "without `profile_ci = true`" call(:mu)
            @test_throws "`parm` is an empty list" call(Symbol[])
            @test [r.param for r in call(:resd_sigma)] == [:resd_sigma]
            @test [r.param for r in call(nothing)] == [:resd_sigma]
        end
        # The Wald call the message points to works.
        @test [r.coef for r in confint(stored; parm = :mu)] == ["(Intercept)", "x"]
    end
end
