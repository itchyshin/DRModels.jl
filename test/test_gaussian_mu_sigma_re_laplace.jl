# Gaussian `y ~ x + f + (1 | g), sigma ~ 1 + (1 | h)` with `marginal = :Laplace`
# (DRM scorecard row re_gaussian_mu_sigma_re, refs #1689). The route already fitted
# this shape under the default `:LA`; only the `:Laplace` validator refused it.
# R reference: drmTMB (data/gaussian_mu_sigma_re_diff/r_reference.R, same data):
#   mu: 0.6006855, 0.4576667, 0.2836202; sigma intercept -0.08837869;
#   sd(g) = 0.4378167; sd(h) ~ 0 (boundary); logLik -415.4607.
using DRModels, DelimitedFiles, Test

@testset "Gaussian (1|g) mu + (1|h) sigma, marginal = :Laplace" begin
    raw, hdr = readdlm(joinpath(@__DIR__, "data", "gaussian_mu_sigma_re_diff", "mu_sigma_re.csv"), ','; header = true)
    col(n) = raw[:, findfirst(==(n), vec(hdr))]
    d = (y = Float64.(col("y")), x = Float64.(col("x")), f = String.(col("f")),
         g = String.(col("g")), h = String.(col("h")))
    form = bf(@formula(y ~ x + f + (1 | g)), @formula(sigma ~ 1 + (1 | h)))
    fit = drm(form, Gaussian(); data = d, marginal = :Laplace)
    θ = coef(fit)
    @test isapprox(θ[1:4], [0.6006855, 0.4576667, 0.2836202, -0.08837869]; atol = 1e-5)
    @test isapprox(loglikelihood(fit), -415.4607; atol = 1e-3)
    @test isapprox(vc(fit)[:g][1, 1], 0.4378167^2; rtol = 1e-3)
    # same likelihood as the default route
    fit_la = drm(form, Gaussian(); data = d)
    @test isapprox(loglikelihood(fit), loglikelihood(fit_la); atol = 1e-8)
    # still refused: AGHQ, and shapes outside the admitted one
    @test_throws ArgumentError drm(form, Gaussian(); data = d, marginal = :AGHQ)
    @test_throws ArgumentError drm(bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1)),
                                   Gaussian(); data = d, marginal = :Laplace)
end
