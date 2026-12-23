# LogNormal residual centring keeps tiny but valid fitted medians (CCE-18 D14-F4, D15-F2).
# The stored LogNormal location is the response-scale median exp(eta). Both the
# Pearson residual and the conditional distribution used for quantile residuals
# floored it at eps() before taking the log, so a median below about 2.2e-16
# (eta < -36) was recentred at log(eps()) instead of at the fitted eta. drmTMB
# centres on the fitted log-location directly.
using DRModels, StatsModels, Test, Random, Statistics

@testset "LogNormal residuals centre on the fitted log-median when it is tiny" begin
    rng = Xoshiro(3)
    n = 60
    y = exp.(-40 .+ 0.5 .* randn(rng, n))
    fit = drm(bf(@formula(y ~ 1)), LogNormal(); data = (y = y,))
    eta = coef(fit)[1]
    sigma = fit.scales[:sigma][1]
    @test eta < log(eps())          # the median is below the old eps() floor
    @test exp(eta) > 0

    pr = residuals(fit; type = :pearson)
    @test pr ≈ (log.(y) .- eta) ./ sigma
    @test abs(mean(pr)) < 1e-6      # intercept-only MLE: log-scale residuals average to zero

    d = DRModels._conditional_dist(LogNormal(), 1; μ = fit.means[:mu],
                                   scales = fit.scales, obs = fit.obs)
    @test d.μ ≈ eta
    @test d.σ ≈ sigma

    # An ordinary median is unchanged by the fix.
    y2 = exp.(1.0 .+ 0.4 .* randn(Xoshiro(4), n))
    fit2 = drm(bf(@formula(y ~ 1)), LogNormal(); data = (y = y2,))
    @test residuals(fit2; type = :pearson) ≈
          (log.(y2) .- coef(fit2)[1]) ./ fit2.scales[:sigma][1]

    # A median that underflows to zero stays finite (floored at floatmin).
    d0 = DRModels._conditional_dist(LogNormal(), 1; μ = [0.0],
                                    scales = Dict(:sigma => [1.0]), obs = Dict(:mu => [1.0]))
    @test isfinite(d0.μ)
end

# The random-intercept mixture, the recorded-mode shift and the conditional fitted
# values go through `_ranef_link`, which must keep a tiny median too.
@testset "LogNormal random-effect link keeps a tiny median" begin
    link, inv = DRModels._ranef_link(LogNormal())
    @test link(exp(-45.0)) ≈ -45.0
    @test inv(link(exp(-45.0))) ≈ exp(-45.0)
    @test isfinite(link(0.0))
end
