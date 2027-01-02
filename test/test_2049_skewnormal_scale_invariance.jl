# refs #2049. SkewNormal() with a random intercept `(1 | g)` must not depend on the units of y.
# y * 1e-4 used to start the random-effect log SD ~3000 residual SDs too high, take a huge first
# BFGS step in the mean coordinates and stop on the lower search wall (log SD ~ -29.3,
# `:degenerate`, 31 nats below the optimum), while scale 1 and 1e-6 converged.
#
# Under y -> s*y the model is equivariant: logLik(s*y) = logLik(y) - n*log(s), mu coefficients
# times s, the sigma intercept and the random-effect log SD plus log(s), sigma slope and nu
# unchanged. The data are stored (Julia's RNG streams differ across versions); they were drawn
# from y = 0.5 + 0.4x + b[g] + sigma(x) * standardised skew-normal error, sigma = exp(-0.72 + 0.30x),
# slant 1.72, sd(b) = 0.3, 20 groups of 15, python `random` seed 20261573.

using DRModels, Test, DelimitedFiles

@testset "SkewNormal (1 | g) is invariant to the units of y (#2049)" begin
    d = readdlm(joinpath(@__DIR__, "fixtures", "skewnormal_scale_2049.csv"), ',', Float64;
                skipstart = 1)
    n = size(d, 1); g = Int.(d[:, 1]); x = d[:, 2]; y0 = d[:, 3]
    f = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ x), @formula(nu ~ 1))

    ref = drm(f, SkewNormal(); data = (; y = y0, x, g))
    @test convergence_status(ref) === :converged
    @test coef(ref, :resd)[1] > -4            # interior: the random-effect SD is not collapsed

    for s in (1e-4, 1e-6, 1e4)
        fit = drm(f, SkewNormal(); data = (; y = s .* y0, x, g))
        @testset "scale = $s" begin
            @test convergence_status(fit) === :converged
            @test coef(fit, :resd)[1] > -4 + log(s)     # not on the lower search wall (-30)
            # exact shifted log-likelihood
            @test loglik(fit) + n * log(s) ≈ loglik(ref) atol = 1e-5 rtol = 0
            # fixed effects, back in the units of the scale-1 fit
            @test coef(fit, :mu) ./ s ≈ coef(ref, :mu) atol = 1e-3 rtol = 0
            @test coef(fit, :sigma)[1] - log(s) ≈ coef(ref, :sigma)[1] atol = 1e-3 rtol = 0
            @test coef(fit, :sigma)[2] ≈ coef(ref, :sigma)[2] atol = 1e-3 rtol = 0
            @test coef(fit, :nu) ≈ coef(ref, :nu) atol = 5e-3 rtol = 0
            # random-effect log SD parity (shifted by log scale)
            @test coef(fit, :resd)[1] - log(s) ≈ coef(ref, :resd)[1] atol = 5e-3 rtol = 0
        end
    end
end


@testset "SkewNormal (1 | g) exact drmTMB parity on R seed-20261573 data (Totoro, #2049)" begin
    raw, _ = readdlm(joinpath(@__DIR__, "fixtures", "skewnormal_2049_r20261573.csv"), ','; header = true)
    y1 = Float64.(raw[:, 1]); x = Float64.(raw[:, 2]); g = String.(raw[:, 3])
    f = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ x), @formula(nu ~ 1))
    # Reference values from drmTMB 0.7.0 on Totoro (R 4.6.1, seed 20261573):
    # scale=1:    ll=-228.2278299574, beta_mu=[1.4126001, 0.7883318], beta_sigma=[-0.7229673, 0.3005629], beta_nu=1.7222472, log_sd_mu=-1.1938037
    # scale=1e-4: ll=2534.8742816357, beta_mu=[1.412600e-4, 7.883310e-5], beta_sigma=[-9.933307, 0.3005630], beta_nu=1.722239, log_sd_mu=-10.40415
    fit1 = drm(f, SkewNormal(); data = (; y = y1, x, g))
    @test convergence_status(fit1) === :converged
    @test loglik(fit1) ≈ -228.2278299574 atol = 1e-4
    @test coef(fit1, :mu) ≈ [1.4126001, 0.7883318] atol = 1e-3
    @test coef(fit1, :sigma) ≈ [-0.7229673, 0.3005629] atol = 1e-3
    @test only(coef(fit1, :nu)) ≈ 1.7222472 atol = 2e-3
    @test only(coef(fit1, :resd)) ≈ -1.1938037 atol = 2e-3

    fit4 = drm(f, SkewNormal(); data = (; y = y1 .* 1e-4, x, g))
    @test convergence_status(fit4) === :converged
    @test loglik(fit4) ≈ 2534.8742816357 atol = 1e-4
    @test coef(fit4, :mu) ≈ [1.412600e-4, 7.883310e-5] atol = 1e-7
    @test coef(fit4, :sigma) ≈ [-9.933307, 0.3005630] atol = 1e-3
    @test only(coef(fit4, :nu)) ≈ 1.722239 atol = 2e-3
    @test only(coef(fit4, :resd)) ≈ -10.40415 atol = 2e-3
end
