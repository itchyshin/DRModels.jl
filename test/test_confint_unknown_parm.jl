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
    end
    # The call the message suggests works.
    msg = try confint(fit; parm = :nothere) catch e; sprint(showerror, e) end
    @test occursin("parm = :mu => \"x\"", msg)
    @test [r.coef for r in confint(fit; parm = :mu => "x")] == ["x"]

    @test [r.param for r in confint(fit; parm = [:sigma, :resd])] == [:sigma, :resd]
    @test length(confint(fit)) == 4
    @test DRModels._present_blocks(fit, [:resd_sigma, :resd, :resd_mu]) == [:resd]
end
