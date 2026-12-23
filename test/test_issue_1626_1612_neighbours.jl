# refs #1626, #1612 — the empty-formula refusals of Gaussian `sigma ~ 0` and Poisson `y ~ 0`
# hold for the other families, which crashed or silently fixed the parameter
using DRModels, Random, Test

@testset "issues 1626/1612: empty formulas in other families" begin
    rng = MersenneTwister(1626)
    n = 80
    x = randn(rng, n)
    g = repeat(1:8, 10)
    count = rand(rng, 0:5, n)
    pos = exp.(randn(rng, n))
    prop = 0.05 .+ 0.9 .* rand(rng, n)
    real = randn(rng, n)
    d = (; x, g, count, pos, prop, real, k = rand(rng, 1:5, n), zo = [rand(rng, (0.0, 1.0, 0.3, 0.7)) for _ in 1:n],
         s = rand(rng, 0:5, n), f = rand(rng, 1:5, n))
    refusal(f, fam) = try
        drm(f, fam; data = d, control = DRMControl(se = false))
        "fitted"
    catch e
        e isa ArgumentError ? sprint(showerror, e) : string(typeof(e))
    end
    refused(f, fam, p) = occursin("`$p ~ 0`", refusal(f, fam))

    @test refused(bf(@formula(pos ~ x), @formula(sigma ~ 0)), LogNormal(), :sigma)
    @test refused(bf(@formula(pos ~ x), @formula(sigma ~ 0)), Gamma(), :sigma)
    @test refused(bf(@formula(pos ~ x), @formula(sigma ~ -1)), Gamma(), :sigma)
    @test refused(bf(@formula(prop ~ x), @formula(sigma ~ 0)), Beta(), :sigma)
    @test refused(bf(@formula(count ~ x), @formula(sigma ~ 0)), NegBinomial2(), :sigma)
    @test refused(bf(@formula(count ~ x), @formula(sigma ~ 0 + (1 | g))), NegBinomial2(), :sigma)
    @test refused(bf(@formula(cbind(s, f) ~ x), @formula(sigma ~ 0)), BetaBinomial(), :sigma)
    @test refused(bf(@formula(k ~ x), @formula(sigma ~ 0)), TruncatedNegBinomial2(), :sigma)
    @test refused(bf(@formula(real ~ x), @formula(sigma ~ 0)), Student(), :sigma)
    @test refused(bf(@formula(real ~ x), @formula(nu ~ 0)), Student(), :nu)
    @test refused(bf(@formula(real ~ x), @formula(nu ~ 0)), SkewNormal(), :nu)
    @test refused(bf(@formula(pos ~ x), @formula(nu ~ 0)), Tweedie(), :nu)
    @test refused(bf(@formula(count ~ x), @formula(zi ~ 0)), Poisson(), :zi)
    @test refused(bf(@formula(count ~ x), @formula(zi ~ 0)), NegBinomial2(), :zi)
    @test refused(bf(@formula(count ~ x), @formula(hu ~ 0)), NegBinomial2(), :hu)
    @test refused(bf(@formula(count ~ x), @formula(hu ~ 0)), TruncatedNegBinomial2(), :hu)
    @test refused(bf(@formula(zo ~ x), @formula(zoi ~ 0)), ZeroOneBeta(), :zoi)
    @test refused(bf(@formula(zo ~ x), @formula(coi ~ 0)), ZeroOneBeta(), :coi)

    # A predictor without an intercept still fits, and a constant `sigma` formula on a family
    # without sigma is still accepted.
    @test refusal(bf(@formula(pos ~ x), @formula(sigma ~ 0 + x)), Gamma()) == "fitted"
    @test refusal(bf(@formula(count ~ x), @formula(sigma ~ 0)), Poisson()) == "fitted"

    for (f, fam) in ((bf(@formula(cbind(s, f) ~ 0)), Binomial()), (bf(@formula(k ~ 0)), TruncatedPoisson()))
        @test occursin("no estimable fixed-effect", refusal(f, fam))
    end
    # TruncatedPoisson has no random effects, so the message must not suggest one.
    @test !occursin("(1 | g)", refusal(bf(@formula(k ~ 0)), TruncatedPoisson()))
    # `1 + 0` keeps its intercept, so there is something to estimate.
    @test refusal(bf(@formula(real ~ x), @formula(sigma ~ 1 + 0)), Gaussian()) == "fitted"
end
