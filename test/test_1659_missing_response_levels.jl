# test_1659_missing_response_levels.jl — issue #1659.
#
# A factor level that occurs only on rows with a missing response is not part of the fit
# (complete cases first, then the level set, as in drmTMB / R's `model.frame`): the
# coefficients name only the remaining levels, and `predict` of the dropped level raises the
# unseen-level error. It no longer becomes an all-zero dummy (Gaussian) or a drm-time error
# that names `predict` (other families).

using DRModels
using Test, Random
import Distributions
using StatsModels: @formula

function _data_1659(family_y)
    f = repeat(["a", "b", "gone"], 15)
    y = Vector{Union{Missing,Float64}}(family_y(f))
    y[f .== "gone"] .= missing
    return (; y, f), f
end

@testset "#1659: a level seen only on missing-response rows" begin
    @testset "Gaussian: the issue's repro" begin
        Random.seed!(20)
        f = repeat(["a", "b", "gone"], 15)
        y0 = (f .== "b") .+ 0.1 .* randn(length(f))
        y = Vector{Union{Missing,Float64}}(y0)
        y[f .== "gone"] .= missing
        fit = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(bf(@formula(y ~ f)), Gaussian(); data = (; y, f))
        @test DRModels._block_coefnames(fit, :mu) == ["(Intercept)", "f: b"]
        @test_throws ArgumentError predict(fit, (; f = ["gone"]))
        @test_throws r"not seen when the model was fitted" predict(fit, (; f = ["gone"]))
        @test isfinite(predict(fit, (; f = ["a"]))[1])

        keep = f .!= "gone"
        ref = drm(bf(@formula(y ~ f)), Gaussian(); data = (; y = y0[keep], f = f[keep]))
        @test coef(fit, :mu) ≈ coef(ref, :mu)
        @test coef(fit, :sigma) ≈ coef(ref, :sigma)
        @test fit.loglik ≈ ref.loglik
        @test predict(fit, (; f = ["b"])) ≈ predict(ref, (; f = ["b"]))
    end

    @testset "Poisson: drm no longer throws a predict error" begin
        Random.seed!(21)
        d, f = _data_1659(f -> rand.(Distributions.Poisson.(exp.(0.5 .+ 0.4 .* (f .== "b")))))
        fit = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(bf(@formula(y ~ f)), Poisson(); data = d)
        @test DRModels._block_coefnames(fit, :mu) == ["(Intercept)", "f: b"]
        @test_throws r"not seen when the model was fitted" predict(fit, (; f = ["gone"]))
        @test isfinite(predict(fit, (; f = ["b"]))[1])
    end

    @testset "every other affected family keeps only the observed levels" begin
        f = repeat(["a", "b", "gone"], 30)
        n = length(f)
        Random.seed!(5)
        mk(v) = (y = Vector{Union{Missing,Float64}}(v); y[f .== "gone"] .= missing; y)
        cases = [
            ("Gamma", Gamma(), mk(rand(Distributions.Gamma(3, 1), n)), ["(Intercept)", "f: b"]),
            ("Beta", Beta(), mk(rand(n) .* 0.8 .+ 0.1), ["(Intercept)", "f: b"]),
            ("NegBinomial2", NegBinomial2(), mk(Float64.(rand(Distributions.Poisson(4), n))), ["(Intercept)", "f: b"]),
            ("Binomial", Binomial(), mk(Float64.(rand(Bool, n))), ["(Intercept)", "f: b"]),
            ("Student", Student(), mk(randn(n)), ["(Intercept)", "f: b"]),
            ("LogNormal", LogNormal(), mk(exp.(randn(n))), ["(Intercept)", "f: b"]),
            ("CumulativeLogit", CumulativeLogit(), mk(Float64.(rand(1:3, n))), ["f: b"]),
        ]
        for (nm, fam, y, expected) in cases
            @testset "$nm" begin
                fit = redirect_stderr(devnull) do
                    drm(bf(@formula(y ~ f)), fam; data = (; y, f))
                end
                @test DRModels._block_coefnames(fit, :mu) == expected
                @test_throws r"not seen when the model was fitted" predict(fit, (; f = ["gone"]))
            end
        end
    end
end
