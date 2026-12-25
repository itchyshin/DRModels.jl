# #1796 (ruling of 23 December 2026): no Wald standard error where the clamp this fit uses is active.
# A capped mean loses only its response-scale SE. A `sigma` row outside the band loses the SE on both
# scales, and NegBinomial2 / TruncatedNegBinomial2 / Gamma / Beta report the clamped sigma there. The bands are those of the
# route, not drmTMB's +-12.
using Test, DRModels, Random, Logging, LinearAlgebra
import Distributions
const _D1796 = Distributions
const _pp1796 = DRModels.predict_parameters

# newdata x at which the linear predictor of block `p` (`~ x`) equals `eta`
_x_at_1796(fit, p, eta) = (eta - coef(fit, p)[1]) / coef(fit, p)[2]
_wald_1796(fit, p, x) = begin
    r = Dict(fit.blocks)[p]
    v = [1.0, x]
    sqrt(dot(v, vcov(fit)[r, r] * v))
end
_quiet_1796(f) = with_logger(f, NullLogger())

@testset "#1796 clamped prediction standard errors" begin
    rng = MersenneTwister(1796)
    n = 400
    x = randn(rng, n)
    g = repeat(1:40; inner = 10)
    mu = exp.(0.5 .+ 0.4 .* x); sg = exp.(-0.7 .+ 0.3 .* x)
    pb = 1 ./ (1 .+ exp.(-(0.2 .+ 0.4 .* x)))
    data = (; x, g,
        yp = Float64.([rand(rng, _D1796.Poisson(m)) for m in mu]),
        yn = Float64.([rand(rng, _D1796.NegativeBinomial(1 / s^2, 1 / (1 + s^2 * m))) for (m, s) in zip(mu, sg)]),
        yg = [rand(rng, _D1796.Gamma(1 / s^2, m * s^2)) for (m, s) in zip(mu, sg)],
        yb = [clamp(rand(rng, _D1796.Beta(q / s^2, (1 - q) / s^2)), 1e-6, 1 - 1e-6) for (q, s) in zip(pb, sg)],
        y = 0.5 .+ 0.4 .* x .+ sg .* randn(rng, n),
        yt = Float64.([rand(rng, _D1796.truncated(_D1796.NegativeBinomial(1 / s^2, 1 / (1 + s^2 * m)); lower = 1))
                       for (m, s) in zip(mu, sg)]))
    sig = @formula(sigma ~ x)

    @testset "capped mean: only the response SE is blanked (Poisson)" begin
        fit = drm(bf(@formula(yp ~ x)), Poisson(); data)
        nd = (; x = [0.0, _x_at_1796(fit, :mu, 29.0), _x_at_1796(fit, :mu, 40.0), _x_at_1796(fit, :mu, -40.0)])
        r = @test_logs (:warn, r"predict_parameters: the standard error of `mu` is NaN in 2 of 4 rows \(row 3, 4\).*clamp_limited") _pp1796(fit, nd; se = true)[:mu]
        @test isnan.(r.se) == [false, false, true, true]
        @test r.value[3] ≈ exp(30) && r.value[4] ≈ exp(-30)          # the capped value itself is unchanged
        @test r.se[2] ≈ r.value[2] * _wald_1796(fit, :mu, nd.x[2]) rtol = 1e-8
        l = @test_logs _pp1796(fit, nd; type = :link, se = true)[:mu]   # link scale: no NaN, no warning
        @test l.se ≈ [_wald_1796(fit, :mu, v) for v in nd.x] rtol = 1e-8
        q = @test_logs (:warn, r"^predict: the standard error of `mu`") predict(fit, nd; se = true)
        @test isequal(q.se, r.se)
        @test all(isfinite, (@test_logs predict(fit, nd; type = :link, se = true)).se)
        @test_logs _pp1796(fit, nd)                                  # point predictions do not warn
    end

    # (family, formula, band, soft-clamp margin; 0 is a hard clamp) of the fixed-effect routes
    for (label, fam, form, band, margin) in (
            ("NegBinomial2", NegBinomial2(), bf(@formula(yn ~ x), sig), 20.0, 3.0),
            ("TruncatedNegBinomial2", TruncatedNegBinomial2(), bf(@formula(yt ~ x), sig), 20.0, 0.0),
            ("Gamma", Gamma(), bf(@formula(yg ~ x), sig), 15.0, 3.0),
            ("Beta", Beta(), bf(@formula(yb ~ x), sig), 15.0, 3.0))
        @testset "sigma outside the band: $label" begin
            fit = drm(form, fam; data)
            etas = [-(band + 1), -(band - 1), 0.0, band - 1, band + 1, band + 40]
            nd = (; x = [_x_at_1796(fit, :sigma, e) for e in etas])
            soft(e) = abs(e) <= band ? e : sign(e) * (band + margin * tanh((abs(e) - band) / margin))
            for type in (:response, :link)
                r = _quiet_1796(() -> _pp1796(fit, nd; type, se = true))[:sigma]
                @test isnan.(r.se) == [true, false, false, false, true, true]
                w = [_wald_1796(fit, :sigma, v) for v in nd.x[2:4]]
                @test r.se[2:4] ≈ (type === :link ? w : exp.(etas[2:4]) .* w) rtol = 1e-7
                @test r.value ≈ (type === :link ? etas : exp.(soft.(etas))) rtol = 1e-7
                @test _pp1796(fit, nd; type)[:sigma] == r.value
            end
            # drmTMB's band is +-12; a row between 12 and this fit's own bound keeps its SE
            nd13 = (; x = [_x_at_1796(fit, :sigma, 13.0)])
            @test isfinite(_quiet_1796(() -> _pp1796(fit, nd13; se = true))[:sigma].se[1])
            # rows of the data are untouched
            @test _pp1796(fit, data)[:sigma] == exp.(hcat(ones(n), x) * coef(fit, :sigma))
            @test sigma(fit) isa Vector{Float64}                    # the record is not a scale
        end
    end

    @testset "a route with a hard clamp: Gamma (1 | g)" begin
        fit = drm(bf(@formula(yg ~ x + (1 | g)), sig), Gamma(); data)
        nd = (; x = [_x_at_1796(fit, :sigma, 14.0), _x_at_1796(fit, :sigma, 17.0)])
        r = _quiet_1796(() -> _pp1796(fit, nd; se = true))[:sigma]
        @test isnan.(r.se) == [false, true]
        @test r.value ≈ exp.([14.0, 15.0]) rtol = 1e-7
        # the quantile residuals read `scales` row by row; the band and a failed-mode flag are not rows
        q = residuals(fit; type = :quantile)
        @test length(q) == n && all(isfinite, q)
        fit.scales[:cond_fit_failed] = [1.0]
        @test residuals(fit; type = :quantile) == q
    end

    @testset "NegBinomial2 mean: the fit's own cap is 20, not 30" begin
        fit = drm(bf(@formula(yn ~ x), sig), NegBinomial2(); data)
        nd = (; x = [_x_at_1796(fit, :mu, 19.0), _x_at_1796(fit, :mu, 25.0)])
        r = _quiet_1796(() -> _pp1796(fit, nd; se = true))[:mu]
        @test isnan.(r.se) == [false, true]
        @test all(isfinite, _quiet_1796(() -> _pp1796(fit, nd; type = :link, se = true))[:mu].se)
    end

    @testset "no clamp, no change: Gaussian, and `marginal = :Laplace`" begin
        fit = drm(bf(@formula(y ~ x), sig), Gaussian(); data)
        nd = (; x = [_x_at_1796(fit, :sigma, 35.0)])
        r = @test_logs _pp1796(fit, nd; se = true)[:sigma]
        @test r.value[1] ≈ exp(35.0) rtol = 1e-7
        @test r.se[1] ≈ exp(35.0) * _wald_1796(fit, :sigma, nd.x[1]) rtol = 1e-7
        lap = drm(bf(@formula(yg ~ x + (1 | g)), @formula(sigma ~ 1)), Gamma(); data, marginal = :Laplace)
        @test DRModels._clamp_band(lap, :sigma) === nothing
    end

    @testset "sparse Laplace band is 4" begin
        K = Matrix(1.0I, 40, 40)
        fit = drm(bf(@formula(yg ~ x + relmat(1 | g)), @formula(sigma ~ 1)), Gamma(); data, K)
        @test DRModels._clamp_band(fit, :sigma) == (-4.0, 4.0, 0.0)
        @test isfinite(_pp1796(fit, data; se = true)[:sigma].se[1])
        # a fit whose own log sigma ended past the clamp
        th = copy(fit.theta); th[Dict(fit.blocks)[:sigma]] .= -4.6
        past = DRModels.DrmFit((f === :theta ? th : getfield(fit, f) for f in fieldnames(typeof(fit)))...)
        r = _quiet_1796(() -> _pp1796(past, (; x = [0.0], g = [1]); se = true))[:sigma]
        @test isnan(r.se[1]) && r.value[1] ≈ exp(-4)
    end
end
