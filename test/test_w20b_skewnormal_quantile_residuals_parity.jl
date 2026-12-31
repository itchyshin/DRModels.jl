module TestW20BSkewNormalQuantileResidualsParity

using DRModels, Test, Random
import Distributions as D
import QuadGK

# Independent reference in response units, following drmTMB's moment inversion.
function native(μ, σ, ν)
    shift = ν / sqrt(1 + ν^2) * sqrt(2 / π)
    ω = σ / sqrt(1 - shift^2)
    D.SkewNormal(μ - ω * shift, ω, ν)
end
function reference(μ, σ, ν, y)
    d = native(μ, σ, ν)
    first(QuadGK.quadgk(t -> D.pdf(d, t), -Inf, y; rtol = 1e-11))
end

@testset "SkewNormal quantile residuals" begin
    @testset "drmTMB CDF" begin
        μ = [-2., 0., 1., 1., 4.]
        scales = Dict(:sigma => [2., 1., 3., 2., 1.], :nu => [-4., 0., 1., 5., -2.])
        # drm_skew_normal_cdf at drmTMB 99bb72f6 for y = -1:3.
        expected = [0.6450383697573597, 0.5, 0.5093497648188784,
                    0.7259504821551309, 0.1572334364702900]
        for (i, y) in enumerate(-1:3)
            d = DRModels._conditional_dist(SkewNormal(), i; μ, scales, obs = nothing)
            @test collect(D.params(d)) ≈ collect(D.params(native(μ[i], scales[:sigma][i], scales[:nu][i])))
            for upper in (false, true)
                p = DRModels._cdf_value(SkewNormal(), i, y; μ, scales, obs = nothing,
                                        gsis = false, mix = nothing, upper)
                @test p ≈ (upper ? 1 - expected[i] : expected[i]) atol = 1e-12
            end
        end
    end

    rng = Random.Xoshiro(20261226)
    n = 240
    x, z, w = (randn(rng, n) for _ in 1:3)
    y = [rand(rng, native(1 + x[i], exp(0.2z[i]), 3 + 0.5w[i])) for i in 1:n]
    data = (; y, x, z, w)
    @testset "fixed and varying scales" begin
        for f in (bf(@formula(y ~ x)), bf(@formula(y ~ x), @formula(sigma ~ z), @formula(nu ~ w)))
            fit = drm(f, SkewNormal(); data)
            q = residuals(fit; type = :quantile, rng = Random.Xoshiro(1))
            @test q == residuals(fit; type = :quantile, quantile_reference = :plugin,
                                 rng = Random.Xoshiro(2))
            p = reference.(fit.means[:mu], fit.scales[:sigma], fit.scales[:nu], y)
            @test maximum(abs.(D.cdf.(D.Normal(), q) .- p)) < 1e-9
        end
    end
    @testset "zero slant" begin
        fit = drm(bf(@formula(y ~ x)), Gaussian(); data)
        skew = drm(bf(@formula(y ~ x)), SkewNormal(); data)
        skew.means[:mu] .= fit.means[:mu]
        skew.scales[:sigma] .= fit.scales[:sigma]
        skew.scales[:nu] .= 0
        @test residuals(skew; type = :quantile) ≈ residuals(fit; type = :quantile) atol = 1e-12
    end
    @testset "ordinary intercept" begin
        g = repeat(1:24; inner = 10)
        yg = y .+ randn(rng, 24)[g]
        fit = drm(bf(@formula(yg ~ x + (1 | g))), SkewNormal(); data = (; yg, x, g))
        q = residuals(fit; type = :quantile)
        @test all(isfinite, q)
        # This Laplace route does not retain the per-row modes.
        @test_throws ArgumentError residuals(fit; type = :quantile, quantile_reference = :plugin)
        b = D.Normal(0, exp(only(coef(fit, :resd))))
        for i in 1:3
            p = first(QuadGK.quadgk(-Inf, Inf; atol = 1e-9) do u
                D.pdf(b, u) * reference(fit.means[:mu][i] + u, fit.scales[:sigma][i],
                                        fit.scales[:nu][i], yg[i])
            end)
            @test D.cdf(D.Normal(), q[i]) ≈ p atol = 1e-8
        end
    end
    @testset "sd(g) fits are refused, not judged without their random effect" begin
        g = repeat(1:24; inner = 10)
        zg = repeat([-1.0, 1.0]; inner = 120)
        yg = y .+ 1.5 .* randn(rng, 24)[g]
        for f in (bf(@formula(yg ~ x + (1 | g)), @formula(nu ~ 1), @formula(sd(g) ~ 1)),
                  bf(@formula(yg ~ x + (1 | g)), @formula(nu ~ 1), @formula(sd(g) ~ zg)))
            fit = drm(f, SkewNormal(); data = (; yg, x, zg, g))
            for reference_kind in (:marginal, :plugin)
                err = try
                    residuals(fit; type = :quantile, quantile_reference = reference_kind)
                    nothing
                catch e
                    e
                end
                @test err isa ArgumentError
                @test err !== nothing && occursin("sd(g)", sprint(showerror, err))
            end
            @test all(isfinite, residuals(fit; re = :zero))
        end
    end
end

end
