# W16D-02-F1, W16D-02-F2, W16D-02-F6: quantile-residual parity fixes.
#   F1 probit/cloglog Binomial residuals used the logit link for the random-intercept
#      mixture and the recorded-mode adjustment;
#   F2 truncated NB2 residuals with a random intercept truncated the mixture of
#      untruncated CDFs instead of mixing the zero-truncated CDFs;
#   F6 the tiny-mean zero-truncated NB2 fallback returned (1, 1) at y = 1, where the
#      limit law (mass at 1) has PIT interval [0, 1].
using DRModels
using Test, Random, Statistics
import Distributions

@testset "W16D-02 quantile-residual link, truncation and tiny-mean fixes" begin
    @testset "F1: Binomial random intercept uses the fitted link" begin
        n = 400
        rng = Xoshiro(3)
        g = repeat(1:40, inner = 10)
        x = randn(rng, n)
        b = 0.8 .* randn(rng, 40)
        for lk in (:logit, :probit, :cloglog)
            fam = DRModels.Binomial(; link = lk)
            p = DRModels._binomial_mean.(Ref(fam), -0.2 .+ 0.5 .* x .+ b[g])
            y = Float64.(rand.(rng, Distributions.Bernoulli.(p)))
            fit = drm(bf(@formula(y ~ x + (1 | g))), fam; data = (y = y, x = x, g = g))
            r = residuals(fit; type = :quantile, rng = Xoshiro(1))
            blk = DRModels._ordinary_resd_block(fit)
            σb = exp(fit.theta[blk.range[1]])
            z, w = DRModels._gauss_hermite(32)
            wk = w ./ sqrt(π)
            link, inv = DRModels._fitted_link(fam)
            ref = Float64[]
            rr = Xoshiro(1)
            for i in eachindex(y)
                a0 = 0.0; a1 = 0.0
                e0 = link(fit.means[:mu][i])
                for k in eachindex(z)
                    d = Distributions.Binomial(1, clamp(inv(e0 + sqrt(2.0) * σb * z[k]), eps(), 1 - eps()))
                    a1 += wk[k] * Distributions.cdf(d, y[i])
                    a0 += wk[k] * Distributions.cdf(d, y[i] - 1)
                end
                U = rand(rr)
                push!(ref, Distributions.quantile(Distributions.Normal(), clamp(a0 + (a1 - a0) * U, eps(), 1 - eps())))
            end
            @test maximum(abs.(r .- ref)) < 1e-10
        end
    end

    @testset "F2: truncated NB2 random intercept mixes the truncated CDFs" begin
        n = 300
        rng = Xoshiro(5)
        g = repeat(1:30, inner = 10)
        x = randn(rng, n)
        b = 0.6 .* randn(rng, 30)
        mu = exp.(0.6 .+ 0.3 .* x .+ b[g])
        y = Float64.([begin
                v = rand(rng, Distributions.NegativeBinomial(2.0, 2.0 / (2.0 + m)))
                while v == 0
                    v = rand(rng, Distributions.NegativeBinomial(2.0, 2.0 / (2.0 + m)))
                end
                v
            end for m in mu])
        fit = drm(bf(@formula(y ~ x + (1 | g))), DRModels.TruncatedNegBinomial2(); data = (y = y, x = x, g = g))
        res = residuals(fit; type = :quantile, rng = Xoshiro(1))
        blk = DRModels._ordinary_resd_block(fit)
        σb = exp(fit.theta[blk.range[1]])
        rr_ = 1 ./ fit.scales[:sigma] .^ 2
        z, w = DRModels._gauss_hermite(32)
        wk = w ./ sqrt(π)
        ref = Float64[]
        rq = Xoshiro(1)
        for i in 1:n
            yi = Int(y[i])
            e0 = log(fit.means[:mu][i])
            aA = 0.0; bA = 0.0
            for k in eachindex(z)
                a, bb = DRModels._ztnb2_pit_interval(rr_[i], exp(e0 + sqrt(2.0) * σb * z[k]), yi)
                aA += wk[k] * a; bA += wk[k] * bb
            end
            U = rand(rq)
            push!(ref, Distributions.quantile(Distributions.Normal(), clamp(aA + (bA - aA) * U, eps(), 1 - eps())))
        end
        @test maximum(abs.(res .- ref)) < 1e-10
    end

    @testset "F6: tiny-mean zero-truncated NB2 fallback keeps the PIT jump at one" begin
        @test DRModels._ztnb2_pit_interval(2.0, 0.0, 1) == (0.0, 1.0)
        @test DRModels._ztnb2_pit_interval(2.0, 0.0, 2) == (1.0, 1.0)
        @test DRModels._ztnb2_pit_interval(2.0, 0.0, 5) == (1.0, 1.0)
        let iv = DRModels._ztnb2_pit_interval(2.0, 0.5, 1)
            @test iv[1] == 0.0 && iv[2] ≈ 0.7111111111111112
        end
    end
    @testset "F1: recorded Laplace modes use the fitted link" begin
        n = 300
        rng = Xoshiro(11)
        x = randn(rng, n)
        y = Float64.(rand.(rng, Distributions.Bernoulli.(1 ./ (1 .+ exp.(-(-0.1 .+ 0.4 .* x))))))
        for lk in (:probit, :cloglog)
            fam = DRModels.Binomial(; link = lk)
            fit = drm(bf(@formula(y ~ x)), fam; data = (y = y, x = x))
            link, inv = DRModels._fitted_link(fam)
            ηre = 0.3 .* randn(Xoshiro(12), n)
            fit.scales[:cond_eta_re] = ηre
            r = residuals(fit; type = :quantile, rng = Xoshiro(1))
            rr = Xoshiro(1)
            ref = Float64[]
            for i in 1:n
                μc = inv(link(fit.means[:mu][i]) + ηre[i])
                d = Distributions.Binomial(1, clamp(μc, eps(), 1 - eps()))
                a0 = Distributions.cdf(d, y[i] - 1); a1 = Distributions.cdf(d, y[i])
                U = rand(rr)
                push!(ref, Distributions.quantile(Distributions.Normal(), clamp(a0 + (a1 - a0) * U, eps(), 1 - eps())))
            end
            @test maximum(abs.(r .- ref)) < 1e-10
        end
    end

    @testset "F2: independent NB2 node-wise reference" begin
        n = 300
        rng = Xoshiro(5)
        g = repeat(1:30, inner = 10)
        x = randn(rng, n)
        b = 0.6 .* randn(rng, 30)
        mu = exp.(0.6 .+ 0.3 .* x .+ b[g])
        y = Float64.([begin
                v = rand(rng, Distributions.NegativeBinomial(2.0, 2.0 / (2.0 + m)))
                while v == 0
                    v = rand(rng, Distributions.NegativeBinomial(2.0, 2.0 / (2.0 + m)))
                end
                v
            end for m in mu])
        fit = drm(bf(@formula(y ~ x + (1 | g))), DRModels.TruncatedNegBinomial2(); data = (y = y, x = x, g = g))
        res = residuals(fit; type = :quantile, rng = Xoshiro(1))
        σb = exp(fit.theta[DRModels._ordinary_resd_block(fit).range[1]])
        rr_ = 1 ./ fit.scales[:sigma] .^ 2
        z, w = DRModels._gauss_hermite(32)
        wk = w ./ sqrt(π)
        rq = Xoshiro(1)
        ind = Float64[]
        mixtrunc = Float64[]
        for i in 1:n
            yi = Int(y[i])
            e0 = log(fit.means[:mu][i])
            # independent: truncated NB2 CDF from Distributions, per node
            aI = 0.0; bI = 0.0
            # old reference: truncate the mixture of untruncated NB2 CDFs
            F0 = 0.0; Fm1 = 0.0; Fy = 0.0
            for k in eachindex(z)
                μk = exp(e0 + sqrt(2.0) * σb * z[k])
                d = Distributions.NegativeBinomial(rr_[i], rr_[i] / (rr_[i] + μk))
                p0 = Distributions.pdf(d, 0)
                Ft(j) = j < 1 ? 0.0 : (Distributions.cdf(d, j) - p0) / (1 - p0)
                aI += wk[k] * Ft(yi - 1); bI += wk[k] * Ft(yi)
                F0 += wk[k] * p0
                Fm1 += wk[k] * (yi - 1 < 0 ? 0.0 : Distributions.cdf(d, yi - 1))
                Fy += wk[k] * Distributions.cdf(d, yi)
            end
            U = rand(rq)
            q(a, b) = Distributions.quantile(Distributions.Normal(), clamp(a + (b - a) * U, eps(), 1 - eps()))
            push!(ind, q(aI, bI))
            push!(mixtrunc, q((Fm1 - F0) / (1 - F0), (Fy - F0) / (1 - F0)))
        end
        @test maximum(abs.(res .- ind)) < 1e-8
        @test maximum(abs.(res .- mixtrunc)) > 1e-3
    end

    @testset "F6: tiny positive means and the Poisson limit" begin
        for μ in (1e-12, 1e-8, 1e-4)
            iv = DRModels._ztnb2_pit_interval(2.0, μ, 1)
            @test iv[1] == 0.0
            @test iv[2] > 0.99
        end
        big = DRModels._ztnb2_pit_interval(1e8, 1.0, 1)
        @test big[1] == 0.0
        @test big[2] ≈ 1 / (ℯ - 1) atol = 1e-5
    end
end

# Probit and cloglog links are exact below 1e-6 (the starting-value helper clips there).
@testset "W16D-02-F1: Binomial link is exact for a fitted probability below 1e-6" begin
    for lk in (:probit, :cloglog), p in (1e-9, 1 - 1e-9)
        fam = DRModels.Binomial(; link = lk)
        for (link, inv) in (DRModels._ranef_link(fam), DRModels._fitted_link(fam))
            exact = lk === :probit ? Distributions.quantile(Distributions.Normal(), p) :
                    log(-log1p(-p))
            @test link(p) ≈ exact
            @test inv(link(p)) ≈ p rtol = 1e-8
        end
    end
end
