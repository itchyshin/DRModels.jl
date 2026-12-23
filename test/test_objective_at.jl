# objective_at against the committed drmTMB 0.7.0 bridge-minus-term fixture
# (generated outputs only; no drmTMB source). The R model is
# `y ~ x + z - z, sigma ~ 1`, which is the same Gaussian location-scale
# design as `y ~ x, sigma ~ 1`.
using DRModels
using Test
using TOML
using DelimitedFiles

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
    # An empty override omits every label, so each keeps its fitted value.
    # That is the unpenalized NLL at the unchanged fitted point.
    @testset "empty override evaluates the fitted unpenalized NLL" begin
        fitted_nll = -loglik(fit)
        for at in (
            Dict{String,Float64}(),
            NamedTuple(),
            Pair{String,Float64}[],
        )
            @test objective_at(fit, at) ≈ fitted_nll atol = 1e-8
            @test objective_at(fit; at) ≈ objective_at(fit, own) atol = 1e-8
        end
        held = copy(fit.theta)
        @test begin
            objective_at(fit, Dict{String,Float64}())
            fit.theta == held
        end
    end
end
