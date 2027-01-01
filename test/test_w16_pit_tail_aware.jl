# W16D-02-F4: continuous PIT residuals were clipped at about +-8.13 even when
# the tail probability was representable. Gaussian rows now return the exact
# standardised residual, the other continuous families invert the smaller tail
# probability, and the clip only applies where that probability underflows.
using DRModels
using Test, Random
import Distributions

const _PITN = Distributions.Normal()

# Overwrite one observed response in a fitted object (the fit stores a plain Dict).
function _pit_with_y(fit, i, yi)
    fit.obs[:mu][i] = yi
    return residuals(fit; type = :quantile, rng = Xoshiro(1))
end

@testset "W16D-02-F4 continuous PIT residuals are not clipped at +-8.13" begin
    rng = Xoshiro(20261215)
    n = 200
    x = randn(rng, n)

    @testset "Gaussian: exact standardised residual" begin
        y = 0.3 .+ 0.5 .* x .+ 0.8 .* randn(rng, n)
        fit = drm(bf(@formula(y ~ x)), Gaussian(); data = (; y, x))
        μ = copy(fit.means[:mu]); σ = fit.scales[:sigma]
        r0 = residuals(fit; type = :quantile, rng = Xoshiro(1))
        @test r0 ≈ (fit.obs[:mu] .- μ) ./ σ rtol = 1e-12
        # two rows 10 and 12 SDs out: R returns -10 and -12, they no longer tie
        for (k, z) in ((1, -10.0), (2, -12.0), (3, 14.0))
            fit.obs[:mu][k] = μ[k] + z * σ[k]
        end
        r = residuals(fit; type = :quantile, rng = Xoshiro(1))
        @test r[1] ≈ -10.0 rtol = 1e-10
        @test r[2] ≈ -12.0 rtol = 1e-10
        @test r[3] ≈ 14.0 rtol = 1e-10
        @test r[1] != r[2]
    end

    @testset "other continuous families: tail-aware inversion" begin
        # Student: an upper-tail row, 1 - F rounds to 0 in Float64 but the ccdf does not
        ys = 0.2 .+ 0.4 .* x .+ 0.7 .* randn(rng, n) ./ sqrt.(rand(rng, n) .+ 0.3)
        fs = drm(bf(@formula(ys ~ x)), Student(); data = (; ys, x))
        μ = copy(fs.means[:mu]); σ = copy(fs.scales[:sigma]); ν = copy(fs.scales[:nu])
        d(i) = μ[i] + σ[i] * Distributions.TDist(ν[i])
        yhi = μ[1] + 3000 * σ[1]
        r = _pit_with_y(fs, 1, yhi)
        S = Distributions.ccdf(d(1), yhi)
        @test 0 < S < 1e-9
        @test r[1] ≈ -Distributions.quantile(_PITN, S) rtol = 1e-10
        @test r[1] > 8.2              # was capped at 8.13

        # Gamma, lower tail: F is tiny but representable
        yg = exp.(0.1 .+ 0.3 .* x .+ 0.25 .* randn(rng, n))
        fg = drm(bf(@formula(yg ~ x)), Gamma(); data = (; yg, x))
        μg = copy(fg.means[:mu]); gsis = DRModels._gamma_sigma_is_shape(fg)
        dg = DRModels._conditional_dist(Gamma(), 2; μ = μg, scales = fg.scales, obs = fg.obs,
                                        gamma_sigma_is_shape = gsis)
        ylo = Distributions.quantile(dg, 1e-30)
        r = _pit_with_y(fg, 2, ylo)
        @test r[2] ≈ Distributions.quantile(_PITN, Distributions.cdf(dg, ylo)) rtol = 1e-8
        @test r[2] < -11              # quantile(Normal(), 1e-30) is about -11.3

        # Gamma, upper tail: the CDF rounds to exactly 1, the ccdf stays positive
        kk = first(k for k in 5:5:5000 if Distributions.cdf(dg, k * Distributions.mean(dg)) == 1.0)
        yup = kk * Distributions.mean(dg)
        Sg = Distributions.ccdf(dg, yup)
        @test 0 < Sg < 1e-15
        r = _pit_with_y(fg, 2, yup)
        @test r[2] ≈ -Distributions.quantile(_PITN, Sg) rtol = 1e-8
        @test r[2] > 8.2

        # LogNormal, upper tail
        fl = drm(bf(@formula(yg ~ x)), LogNormal(); data = (; yg, x))
        μl = copy(fl.means[:mu]); σl = copy(fl.scales[:sigma])
        yl = exp(log(μl[3]) + 12 * σl[3])
        r = _pit_with_y(fl, 3, yl)
        @test r[3] ≈ 12.0 rtol = 1e-6
    end

    @testset "Gaussian log-sigma mixture: weighted upper tail" begin
        g = repeat(1:20, inner = 10)
        yb = 0.2 .+ 0.5 .* x .+ exp.(-0.4 .+ 0.5 .* randn(rng, 20))[g] .* randn(rng, n)
        fm = drm(bf(@formula(yb ~ x), @formula(sigma ~ 1 + (1 | g))), Gaussian(); data = (; yb, x, g))
        blk = DRModels._ordinary_resd_block(fm)
        σb = exp(fm.theta[blk.range[1]])
        μ = copy(fm.means[:mu]); σ0 = copy(fm.scales[:sigma])
        z, w = DRModels._gauss_hermite(32); wk = w ./ sqrt(π)
        Smix(yv) = sum(wk[k] * Distributions.ccdf(Distributions.Normal(μ[1], σ0[1] * exp(sqrt(2.0) * σb * z[k])), yv) for k in eachindex(z))
        yhi = μ[1] + σ0[1] * first(m for m in 20.0:20.0:2000.0 if Smix(μ[1] + m * σ0[1]) < 1e-20)
        S = Smix(yhi)
        @test 0 < S < 1e-12
        r = _pit_with_y(fm, 1, yhi)
        @test r[1] ≈ -Distributions.quantile(_PITN, S) rtol = 1e-8
        @test r[1] > 8.2
    end

    @testset "clipped only on true underflow" begin
        ys = 0.2 .+ 0.4 .* x .+ 0.7 .* randn(rng, n)
        fs = drm(bf(@formula(ys ~ x)), Student(); data = (; ys, x))
        μ = copy(fs.means[:mu]); σ = copy(fs.scales[:sigma])
        r = _pit_with_y(fs, 1, μ[1] + 1e300 * σ[1])   # ccdf underflows to 0
        @test isfinite(r[1])
        @test r[1] ≈ -Distributions.quantile(_PITN, floatmin(Float64))
    end

    @testset "ordinary rows are unchanged to 1e-12" begin
        yb = 0.1 .+ 0.3 .* x .+ 0.6 .* randn(rng, n)
        fb = drm(bf(@formula(yb ~ x)), Student(); data = (; yb, x))
        r = residuals(fb; type = :quantile, rng = Xoshiro(1))
        μ = fb.means[:mu]; σ = fb.scales[:sigma]; ν = fb.scales[:nu]
        ref = [Distributions.quantile(_PITN, clamp(Distributions.cdf(μ[i] .+ σ[i] * Distributions.TDist(ν[i]), fb.obs[:mu][i]), eps(), 1 - eps())) for i in eachindex(μ)]
        @test maximum(abs.(r .- ref)) < 1e-9
    end
end
