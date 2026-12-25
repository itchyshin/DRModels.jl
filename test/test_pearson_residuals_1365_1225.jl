# Dedicated tests for GitHub issue #1365 (`residuals(fit; type = :pearson)`).
#
# Most of #1365 is already implemented on main (see `test/test_pearson_residuals.jl`
# and `test/fixtures/pearson/`). This file pins the exact issue reproducer numbers
# (Poisson and LogNormal), closed-form identities, missing-response kept-row behavior,
# non-default `re` / `quantile_reference` / `type = :deviance` refusals, and the refusal of
# TruncatedPoisson, bivariate and random-effect fits. The families added on 2026-12-25
# (Student, SkewNormal, Tweedie, ZeroOneBeta, BetaBinomial, CumulativeLogit, zero-inflated,
# zero-truncated and hurdle counts) are checked against drmTMB in test_pearson_residuals.jl and
# against sums over the support at the end of this file.

using DRModels
using Test, Random
import Distributions

function _err_msg_1365(f)
    try
        f()
        return ""
    catch e
        e isa ArgumentError ? (return e.msg) : rethrow()
    end
end

@testset "Issue #1365: exact reproducer (Poisson and LogNormal)" begin
    x = [0.843381, -0.885564, 0.116445, -0.252533, -0.093041, 0.252174, -0.66884, -0.341778,
         0.079249, 0.943025, 0.642379, -0.641913, 0.990344, 0.63205, -0.116367, 0.853758,
         -0.131609, 0.288373, -0.354713, 0.520755, 0.112061, 0.321753, -0.161323, -0.728472,
         -0.339061, -0.009352, -0.999365, -0.676189, -0.159613, 0.970164, 0.446816, -0.428597,
         -0.163913, -0.598804, 0.151841, 0.963041, 0.841137, -0.059447, 0.53641, 0.193308,
         0.868528, -0.093836, -0.569138, 0.38943, 0.591943, -0.433619, 0.027803, -0.714939,
         -0.77123, -0.3956, -0.768218, 0.623997, 0.107786, -0.190712, 0.7458, -0.050657,
         -0.550017, -0.381317, -0.650162, -0.660381]
    y = [6, 0, 2, 1, 1, 0, 2, 1, 4, 4, 2, 1, 3, 0, 1, 2, 0, 2, 1, 3, 2, 2, 1, 1, 1, 1, 2, 1,
         1, 6, 3, 3, 4, 3, 2, 3, 3, 4, 3, 0, 2, 2, 2, 2, 2, 1, 3, 1, 0, 2, 0, 1, 1, 1, 3, 2,
         2, 2, 3, 1]

    @testset "Poisson" begin
        data = (; y, x)
        f = drm(bf(@formula(y ~ x)), DRModels.Poisson(); data)
        @test is_converged(f)

        resp = residuals(f; type = :response)
        pr = residuals(f; type = :pearson)
        mu = fitted(f)

        @test pr isa Vector{Float64}
        @test length(pr) == length(y) && all(isfinite, pr)
        @test resp[1:3] ≈ [3.0597210, -1.1033815, 0.0527652] atol = 1e-6
        @test pr[1:3] ≈ [1.7843809, -1.0504197, 0.0378127] atol = 1e-6
        @test pr ≈ (y .- mu) ./ sqrt.(mu) rtol = 1e-12
    end

    @testset "LogNormal (log scale, differs from response scale)" begin
        z = Float64.(y .+ 1)
        data = (; z, x)
        fl = drm(bf(@formula(z ~ x)), DRModels.LogNormal(); data)
        @test is_converged(fl)

        pr = residuals(fl; type = :pearson)
        pp = predict_parameters(fl, data)
        m_resp = fitted(fl)
        sd_resp = m_resp .* sqrt.(exp.(pp[:sigma] .^ 2) .- 1.0)
        resp_std = (z .- m_resp) ./ sd_resp

        @test pr isa Vector{Float64}
        @test length(pr) == length(z) && all(isfinite, pr)
        @test pr[1:3] ≈ [1.5628332, -1.4855934, 0.2140454] atol = 1e-6
        @test pr ≈ (log.(z) .- log.(pp[:mu])) ./ pp[:sigma] rtol = 1e-12
        @test resp_std[1:3] ≈ [1.7426658, -1.1470400, -0.0030147] atol = 1e-6
        @test !(pr ≈ resp_std)
    end
end

@testset "Issue #1365: closed-form identities across all 7 supported families" begin
    rng = Random.Xoshiro(1365)
    n = 180
    x = randn(rng, n)
    zoff = 0.25 .* randn(rng, n)
    v = 0.05 .+ 0.25 .* rand(rng, n)

    @testset "Gaussian (homoscedastic, heteroscedastic, meta_V, REML)" begin
        y = 0.4 .+ 0.7 .* x .+ exp.(-0.2 .+ 0.3 .* x) .* randn(rng, n)
        d = (; y, x, v)

        f1 = drm(bf(@formula(y ~ x)), DRModels.Gaussian(); data = d)
        @test residuals(f1; type = :pearson) ≈ (y .- fitted(f1)) ./ sigma(f1) rtol = 1e-12

        f2 = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), DRModels.Gaussian(); data = d)
        @test residuals(f2; type = :pearson) ≈ (y .- fitted(f2)) ./ sigma(f2) rtol = 1e-12

        f3 = drm(bf(@formula(y ~ x + meta_V(v)), @formula(sigma ~ 1)), DRModels.Gaussian(); data = d)
        σ_het = exp(only(coef(f3, :sigma)))
        @test residuals(f3; type = :pearson) ≈ (y .- fitted(f3)) ./ sqrt.(v .+ σ_het^2) rtol = 1e-12

        f4 = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), DRModels.Gaussian(); data = d, method = :REML)
        @test residuals(f4; type = :pearson) ≈ (y .- fitted(f4)) ./ sigma(f4) rtol = 1e-12
    end

    @testset "Poisson with offset" begin
        η = 0.5 .+ 0.4 .* x .+ zoff
        y = [Float64(rand(rng, Distributions.Poisson(exp(e)))) for e in η]
        d = (; y, x, zoff)
        f = drm(bf(@formula(y ~ 1 + x + offset(zoff))), DRModels.Poisson(); data = d)
        μ = fitted(f)
        @test residuals(f; type = :pearson) ≈ (y .- μ) ./ sqrt.(μ) rtol = 1e-12
    end

    @testset "NegBinomial2 (constant and varying sigma)" begin
        θ = 2.5
        y = [Float64(rand(rng, Distributions.NegativeBinomial(θ, θ / (θ + exp(0.6 + 0.35 * xi))))) for xi in x]
        d = (; y, x)

        for frm in (bf(@formula(y ~ x)), bf(@formula(y ~ x), @formula(sigma ~ x)))
            f = drm(frm, NegBinomial2(); data = d)
            μ = fitted(f)
            σ = sigma(f)
            @test residuals(f; type = :pearson) ≈ (y .- μ) ./ sqrt.(μ .+ μ .^ 2 .* σ .^ 2) rtol = 1e-12
        end

        # Near-Poisson limit (φ > 1e10 * max(μ, 1)): `_nb2_conditional` switches to Poisson.
        d_lim = DRModels._conditional_dist(NegBinomial2(), 1; μ = [10.0],
                                           scales = Dict(:sigma => [1e-7]), obs = Dict(:mu => [12.0]))
        @test d_lim isa Distributions.Poisson
        @test Distributions.mean(d_lim) ≈ 10.0
        @test Distributions.var(d_lim) ≈ 10.0
    end

    @testset "Gamma (constant and varying sigma)" begin
        y = [rand(rng, Distributions.Gamma(5.0, exp(0.3 + 0.4 * xi) / 5.0)) for xi in x]
        d = (; y, x)
        for frm in (bf(@formula(y ~ x), @formula(sigma ~ 1)), bf(@formula(y ~ x), @formula(sigma ~ x)))
            f = drm(frm, DRModels.Gamma(); data = d)
            μ = fitted(f)
            σ = sigma(f)
            @test residuals(f; type = :pearson) ≈ (y .- μ) ./ (μ .* σ) rtol = 1e-12
        end
    end

    @testset "Beta (constant and varying sigma)" begin
        φ = 8.0
        y = [clamp(rand(rng, Distributions.Beta((1 / (1 + exp(-(0.1 + 0.5 * xi)))) * φ,
                                                (1 - 1 / (1 + exp(-(0.1 + 0.5 * xi)))) * φ)),
                   1e-5, 1 - 1e-5) for xi in x]
        d = (; y, x)
        for frm in (bf(@formula(y ~ x), @formula(sigma ~ 1)), bf(@formula(y ~ x), @formula(sigma ~ x)))
            f = drm(frm, DRModels.Beta(); data = d)
            μ = fitted(f)
            φ̂ = 1.0 ./ sigma(f) .^ 2
            @test residuals(f; type = :pearson) ≈ (y .- μ) ./ sqrt.(μ .* (1 .- μ) ./ (φ̂ .+ 1.0)) rtol = 1e-12
        end
    end

    @testset "LogNormal (varying sigma)" begin
        y = exp.(0.2 .+ 0.35 .* x .+ exp.(-0.9 .+ 0.25 .* x) .* randn(rng, n))
        d = (; y, x)
        f = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), DRModels.LogNormal(); data = d)
        pp = predict_parameters(f, d)
        @test residuals(f; type = :pearson) ≈ (log.(y) .- log.(pp[:mu])) ./ pp[:sigma] rtol = 1e-12
    end

    @testset "Binomial (varying trials, Bernoulli 0/1, probit, cloglog)" begin
        ntr = Float64.(rand(rng, 2:12, n))
        p_true = 1.0 ./ (1.0 .+ exp.(-(-0.1 .+ 0.6 .* x)))
        s = Float64.([rand(rng, Distributions.Binomial(Int(ntr[i]), p_true[i])) for i in 1:n])
        fl = ntr .- s
        d = (; s, fl, x)

        for fam in (DRModels.Binomial(), DRModels.Binomial(; link = :probit), DRModels.Binomial(; link = :cloglog))
            f = drm(bf(@formula(cbind(s, fl) ~ x)), fam; data = d)
            p = fitted(f)
            r = residuals(f; type = :pearson)
            @test r isa Vector{Float64} && all(isfinite, r)
            @test r ≈ (s ./ ntr .- p) ./ sqrt.(p .* (1 .- p) ./ ntr) rtol = 1e-12
        end

        yb = Float64.(rand(rng, n) .< p_true)
        fb = drm(bf(@formula(y ~ x)), DRModels.Binomial(); data = (; y = yb, x))
        pb = fitted(fb)
        @test residuals(fb; type = :pearson) ≈ (yb .- pb) ./ sqrt.(pb .* (1 .- pb)) rtol = 1e-12
    end
end

@testset "Issue #1365: missing responses return kept rows only" begin
    rng = Random.Xoshiro(13650)
    n = 100
    x = randn(rng, n)
    drop = [3, 17, 52, 88]
    keep = setdiff(1:n, drop)

    yp = Vector{Union{Missing,Float64}}([Float64(rand(rng, Distributions.Poisson(exp(0.4 + 0.4 * xi)))) for xi in x])
    yp[drop] .= missing
    fp_miss = drm(bf(@formula(y ~ x)), DRModels.Poisson(); data = (; y = yp, x))
    fp_cc = drm(bf(@formula(y ~ x)), DRModels.Poisson(); data = (; y = Float64.(yp[keep]), x = x[keep]))
    rp = residuals(fp_miss; type = :pearson)
    @test length(rp) == length(keep) == nobs(fp_miss) && !any(isnan, rp)
    @test rp ≈ residuals(fp_cc; type = :pearson) rtol = 1e-10

    yl = Vector{Union{Missing,Float64}}(exp.(0.2 .+ 0.3 .* x .+ 0.3 .* randn(rng, n)))
    yl[drop] .= missing
    fl_miss = drm(bf(@formula(y ~ x)), DRModels.LogNormal(); data = (; y = yl, x))
    fl_cc = drm(bf(@formula(y ~ x)), DRModels.LogNormal(); data = (; y = Float64.(yl[keep]), x = x[keep]))
    rl = residuals(fl_miss; type = :pearson)
    @test length(rl) == length(keep) == nobs(fl_miss) && !any(isnan, rl)
    @test rl ≈ residuals(fl_cc; type = :pearson) rtol = 1e-10

    ntr = Float64.(rand(rng, 2:10, n))
    s_raw = Float64.([rand(rng, Distributions.Binomial(Int(ntr[i]), 0.5)) for i in 1:n])
    s = Vector{Union{Missing,Float64}}(s_raw)
    fl = ntr .- s_raw
    s[drop] .= missing
    fb_miss = drm(bf(@formula(cbind(s, fl) ~ x)), DRModels.Binomial(); data = (; s, fl, x))
    fb_cc = drm(bf(@formula(cbind(s, fl) ~ x)), DRModels.Binomial();
                data = (; s = Float64.(s[keep]), fl = fl[keep], x = x[keep]))
    rb = residuals(fb_miss; type = :pearson)
    @test length(rb) == length(keep) == nobs(fb_miss) && !any(isnan, rb)
    @test rb ≈ residuals(fb_cc; type = :pearson) rtol = 1e-10
end

@testset "Issue #1365: keyword argument validation" begin
    rng = Random.Xoshiro(13651)
    n = 80
    x = randn(rng, n)
    y = 1.0 .+ 0.5 .* x .+ randn(rng, n)
    fit = drm(bf(@formula(y ~ x)), DRModels.Gaussian(); data = (; y, x))
    pr = residuals(fit; type = :pearson)

    # Defaults are accepted and identical to bare call.
    @test residuals(fit; type = :pearson, re = :conditional, quantile_reference = :marginal) == pr

    # `type = :deviance` and unknown types are refused by name.
    msg_dev = _err_msg_1365(() -> residuals(fit; type = :deviance))
    @test occursin(":pearson", msg_dev) && occursin(":deviance", msg_dev)

    msg_unk = _err_msg_1365(() -> residuals(fit; type = :other))
    @test occursin(":pearson", msg_unk) && occursin(":other", msg_unk)

    # Non-default `re` and `quantile_reference` are refused for `type = :pearson`.
    for bad_re in (:zero, :nope)
        msg = _err_msg_1365(() -> residuals(fit; type = :pearson, re = bad_re))
        @test occursin("re = :$bad_re", msg) && occursin("type = :response", msg)
    end
    for bad_qr in (:plugin, :nope)
        msg = _err_msg_1365(() -> residuals(fit; type = :pearson, quantile_reference = bad_qr))
        @test occursin("quantile_reference = :$bad_qr", msg) && occursin("type = :quantile", msg)
    end
end

@testset "Issue #1365: unsupported families, bivariate, and non-fixed routes refused by name" begin
    rng = Random.Xoshiro(13652)
    n = 150
    x = randn(rng, n)
    g = string.("g", rand(rng, 1:15, n))
    v = 0.05 .+ 0.2 .* rand(rng, n)
    yc = 0.5 .+ 0.5 .* x .+ randn(rng, n)
    y2 = 0.2 .+ 0.3 .* x .+ 0.5 .* yc .+ randn(rng, n)
    ypos_int = Float64.(rand(rng, 1:6, n))
    yz = Float64[rand(rng) < 0.3 ? 0.0 : rand(rng, 1:6) for _ in 1:n]
    s = Float64.(rand(rng, 0:8, n))
    fl = 8.0 .- s
    d = (; x, g, v, yc, y2, ypos_int, yz, s, fl)

    @testset "unsupported family: TruncatedPoisson()" begin
        fit = drm(bf(@formula(ypos_int ~ x)), TruncatedPoisson(); data = d)
        msg = _err_msg_1365(() -> residuals(fit; type = :pearson))
        @test occursin("not implemented for TruncatedPoisson()", msg)
        @test occursin("type = :quantile", msg)
    end

    @testset "bivariate Gaussian refused" begin
        fbiv = drm(bf(mu1 = @formula(yc ~ x), mu2 = @formula(y2 ~ x),
                      sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
                      rho12 = @formula(rho12 ~ 1)), DRModels.Gaussian(); data = d)
        msg = _err_msg_1365(() -> residuals(fbiv; type = :pearson))
        @test occursin("univariate only", msg)
    end

    @testset "random effects and meta_V + RE refused" begin
        non_fixed = [
            ("Gaussian (1|g)", () -> drm(bf(@formula(yc ~ x + (1 | g))), DRModels.Gaussian(); data = d)),
            ("Gaussian sigma (1|g)", () -> drm(bf(@formula(yc ~ x), @formula(sigma ~ 1 + (1 | g))), DRModels.Gaussian(); data = d)),
            ("Gaussian meta_V + (1|g)", () -> drm(bf(@formula(yc ~ x + meta_V(v) + (1 | g)), @formula(sigma ~ 1)), DRModels.Gaussian(); data = d)),
            ("Poisson (1|g)", () -> drm(bf(@formula(yz ~ x + (1 | g))), DRModels.Poisson(); data = d)),
            ("Binomial (1|g)", () -> drm(bf(@formula(cbind(s, fl) ~ x + (1 | g))), DRModels.Binomial(); data = d)),
            ("LogNormal (1|g)", () -> drm(bf(@formula(ypos_int ~ x + (1 | g))), DRModels.LogNormal(); data = d)),
        ]
        for (label, mk) in non_fixed
            fit = mk()
            msg = _err_msg_1365(() -> residuals(fit; type = :pearson))
            @testset "$label" begin
                @test occursin("fixed-effect fits only", msg)
                @test occursin("type = :quantile", msg)
            end
        end
    end
end

# The mean and the variance worked out from the fitted probabilities themselves, summed over the
# support, so no closed form of the source is repeated here.
@testset "Issue #1365: mean and SD agree with the sum over the support" begin
    rng = Random.Xoshiro(13653)
    n = 200
    x = randn(rng, n)
    count = Float64[rand(rng, Distributions.NegativeBinomial(3, 3 / (3 + exp(0.6 + 0.3 * xi)))) for xi in x]
    d = (; x, yz = [rand(rng) < 0.25 ? 0.0 : c for c in count], ypos = count .+ 1,
         s = Float64.(rand(rng, 0:8, n)), yo = rand(rng, 1:4, n))
    d = merge(d, (; fl = 8.0 .- d.s))
    function standardised(y, support, pr)
        m = sum(support .* pr)
        return (y - m) / sqrt(sum(abs2.(support .- m) .* pr))
    end
    nb2(mu, s) = Distributions.NegativeBinomial(1 / s^2, 1 / (1 + mu * s^2))
    k = 0:2000

    zip = drm(bf(@formula(yz ~ x), @formula(zi ~ 1)), DRModels.Poisson(); data = d)
    mu, zi = zip.means[:mu], zip.scales[:zi]
    @test residuals(zip; type = :pearson) ≈ [standardised(d.yz[i], k, (k .== 0) .* zi[i] .+
        (1 - zi[i]) .* Distributions.pdf.(Distributions.Poisson(mu[i]), k)) for i in 1:n] rtol = 1e-8

    zinb = drm(bf(@formula(yz ~ x), @formula(sigma ~ 1), @formula(zi ~ 1)), NegBinomial2(); data = d)
    mu, zi, s = zinb.means[:mu], zinb.scales[:zi], zinb.scales[:sigma]
    @test residuals(zinb; type = :pearson) ≈ [standardised(d.yz[i], k, (k .== 0) .* zi[i] .+
        (1 - zi[i]) .* Distributions.pdf.(nb2(mu[i], s[i]), k)) for i in 1:n] rtol = 1e-8

    trunc = drm(bf(@formula(ypos ~ x), @formula(sigma ~ 1)), TruncatedNegBinomial2(); data = d)
    mu, s = trunc.means[:mu], trunc.scales[:sigma]
    positive(i) = (k .> 0) .* Distributions.pdf.(nb2(mu[i], s[i]), k) ./ (1 - Distributions.pdf(nb2(mu[i], s[i]), 0))
    @test residuals(trunc; type = :pearson) ≈ [standardised(d.ypos[i], k, positive(i)) for i in 1:n] rtol = 1e-8

    hurdle = drm(bf(@formula(yz ~ x), @formula(sigma ~ 1), @formula(hu ~ x)), NegBinomial2(); data = d)
    mu, s, hu = hurdle.means[:mu], hurdle.scales[:sigma], hurdle.scales[:hu]
    @test residuals(hurdle; type = :pearson) ≈ [standardised(d.yz[i], k,
        (k .== 0) .* hu[i] .+ (1 - hu[i]) .* positive(i)) for i in 1:n] rtol = 1e-8

    bb = drm(bf(@formula(cbind(s, fl) ~ x), @formula(sigma ~ 1)), DRModels.BetaBinomial(); data = d)
    p, phi = fitted(bb), 1 ./ sigma(bb) .^ 2
    @test residuals(bb; type = :pearson) ≈ [standardised(d.s[i], 0:8, Distributions.pdf.(
        Distributions.BetaBinomial(8, p[i] * phi[i], (1 - p[i]) * phi[i]), 0:8)) for i in 1:n] rtol = 1e-8

    ord = drm(bf(@formula(yo ~ x)), CumulativeLogit(); data = d)
    cuts, eta = ord.scales[:ordinal_cuts], ord.scales[:ordinal_eta]
    pr(i) = diff([0; 1 ./ (1 .+ exp.(eta[i] .- cuts)); 1])
    @test residuals(ord; type = :pearson) ≈ [standardised(d.yo[i], 1:4, pr(i)) for i in 1:n] rtol = 1e-8
end
