# objective_at against the committed drmTMB 0.7.0 bridge-minus-term fixture
# (generated outputs only; no drmTMB source). The R model is
# `y ~ x + z - z, sigma ~ 1`, which is the same Gaussian location-scale
# design as `y ~ x, sigma ~ 1`.
using DRModels
using Test
using TOML
using DelimitedFiles
using Logging, StableRNGs
import Distributions

const _OBJ_FIX = joinpath(@__DIR__, "parity", "fixtures", "bridge-minus-term")

function _obj_fixture()
    expected = TOML.parsefile(joinpath(_OBJ_FIX, "expected.toml"))
    raw, hdr = readdlm(joinpath(_OBJ_FIX, "data.csv"), ',', Any; header = true)
    cols = String.(vec(hdr))
    data = NamedTuple{Tuple(Symbol.(cols))}(Tuple(Float64.(raw[:, j]) for j in eachindex(cols)))
    return expected, data
end

@testset "objective_at matches drmTMB -logLik on bridge-minus-term (#1698)" begin
    expected, data = _obj_fixture()
    coefs = expected["coef"]
    r_loglik = expected["fit"]["loglik"]
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = data)
    @test coef(fit, :mu) ≈ [coefs["mu_(Intercept)"], coefs["mu_x"]] atol = 1e-6
    @test coef(fit, :sigma) ≈ [coefs["sigma_(Intercept)"]] atol = 1e-6
    at_hat = Dict(
        "fixef:mu:(Intercept)" => coefs["mu_(Intercept)"],
        "fixef:mu:x" => coefs["mu_x"],
        "fixef:sigma:(Intercept)" => coefs["sigma_(Intercept)"],
    )
    # drmTMB: objective_at(fit, at = fitted coefficients) == -logLik(fit).
    @test objective_at(fit, at_hat) ≈ -r_loglik atol = 1e-6
    @test objective_at(fit; at = at_hat) ≈ -r_loglik atol = 1e-6
    own = Dict(
        "fixef:mu:(Intercept)" => coef(fit, :mu)[1],
        "fixef:mu:x" => coef(fit, :mu)[2],
        "fixef:sigma:(Intercept)" => coef(fit, :sigma)[1],
    )
    @test objective_at(fit, own) ≈ -loglik(fit) atol = 1e-8
    moved = merge(at_hat, Dict("fixef:mu:x" => coefs["mu_x"] + 0.25))
    @test objective_at(fit, moved) > -r_loglik + 1
    @test_throws ArgumentError objective_at(fit, Dict("sd:g" => 0.3))
    theta_before = copy(fit.theta)
    objective_at(fit, moved)
    @test fit.theta == theta_before
    # drmTMB refuses an empty `at` and a value that is not one finite number.
    @testset "empty and non-finite `at` are refused" begin
        for at in (Dict{String,Float64}(), NamedTuple(), Pair{String,Float64}[])
            @test_throws "`at` is empty" objective_at(fit, at)
            @test_throws "`at` is empty" objective_at(fit; at)
        end
        for bad in (NaN, Inf, missing, "1", [1.0])
            @test_throws "one finite number" objective_at(fit, Dict("fixef:mu:x" => bad))
        end
    end
end

# At the estimates the value is -loglik(fit) on every route, or the call is refused.
@testset "objective_at equals -loglik at the estimates, by route (#1698)" begin
    rng = StableRNG(1702)
    G = 30; m = 12; n = G * m
    g = repeat(1:G, inner = m); h = repeat(1:20, 18); x = randn(rng, n)
    b = 0.5 .* randn(rng, G); b2 = 0.6 .* b .+ 0.3 .* randn(rng, G)
    mu = exp.(0.5 .+ 0.3 .* x .+ b[g]); r = exp.(1.0 .- 2 .* b2[g])
    y = [Float64(rand(rng, Distributions.NegativeBinomial(r[i], r[i] / (r[i] + mu[i])))) for i in 1:n]
    yg = 0.3 .+ 0.5 .* x .+ b[g] .+ 0.7 .* randn(rng, n)
    d = (; y, yg, x, g = string.(g), h = string.(h), big = 1e3 .* yg)
    s1 = @formula(sigma ~ 1)
    G_, P_, NB_ = DRModels.Gaussian(), DRModels.Poisson(), NegBinomial2()
    routes = [
        ("NB2 linked effects", bf(@formula(y ~ x + (1 | p | g)), @formula(sigma ~ 1 + (1 | p | g))), NB_, (;)),
        ("Gaussian (1 | g)", bf(@formula(yg ~ x + (1 | g)), s1), G_, (;)),
        ("Gaussian (1 | g) REML", bf(@formula(yg ~ x + (1 | g)), s1), G_, (; method = :REML)),
        ("Gaussian fixed REML", bf(@formula(yg ~ x), s1), G_, (; method = :REML)),
        ("Gaussian sigma ~ x REML", bf(@formula(yg ~ x), @formula(sigma ~ x)), G_, (; method = :REML)),
        ("Gaussian large response", bf(@formula(big ~ x + (1 | g)), s1), G_, (;)),
        ("Gaussian (1 + x | g)", bf(@formula(yg ~ x + (1 + x | g)), s1), G_, (;)),
        ("Gaussian crossed", bf(@formula(yg ~ x + (1 | g) + (1 | h)), s1), G_, (;)),
        ("Poisson (1 | g)", bf(@formula(y ~ x + (1 | g))), P_, (;)),
        ("Poisson crossed", bf(@formula(y ~ x + (1 | g) + (1 | h))), P_, (;)),
        ("NB2 (1 | g)", bf(@formula(y ~ x + (1 | g)), s1), NB_, (;)),
    ]
    quiet(f) = with_logger(f, NullLogger())
    for (nm, f, fam, kw) in routes
        @testset "$nm" begin
            fit = quiet(() -> drm(f, fam; data = d, kw...))
            reml = fit.estim_method === :REML
            lab, est = reml ? ("fixef:sigma:(Intercept)", coef(fit, :sigma)[1]) :
                              ("fixef:mu:x", coef(fit, :mu)[2])
            @test objective_at(fit, Dict(lab => est)) ≈ -fit.loglik rtol = 1e-6
            step = nm == "Gaussian large response" ? 1000.0 : 1.0
            @test objective_at(fit, Dict(lab => est + step)) > -fit.loglik + 1
            # drmTMB refuses these too: REML integrates the mean coefficients out.
            reml && @test_throws "restricted likelihood" objective_at(fit, Dict("fixef:mu:x" => 0.5))
        end
    end
    # A crossed REML fit used to keep its ML objective next to a REML log-likelihood, and was refused.
    crossed = quiet(() -> drm(bf(@formula(yg ~ x + (1 | g) + (1 | h)), s1), G_; data = d, method = :REML))
    @test objective_at(crossed, Dict("fixef:sigma:(Intercept)" => 0.1)) > -crossed.loglik
end
