using DRModels
using Test, Random

# refs #1969: positional `biv_gaussian()` must translate drmTMB `miss_control(rule = :drmtmb)`
# the same way as `drm(...; family = biv_gaussian(), ...)`.
@testset "biv_gaussian missing-control parity (refs #1969)" begin
    Random.seed!(20261227)
    n = 120
    x = randn(n)
    μ1 = 0.4 .+ 0.5 .* x
    μ2 = -0.1 .+ 0.3 .* x
    σ1 = fill(0.5, n)
    σ2 = fill(0.7, n)
    ρ = fill(0.25, n)
    z1 = randn(n)
    z2 = randn(n)
    y1 = μ1 .+ σ1 .* z1
    y2 = μ2 .+ σ2 .* (ρ .* z1 .+ sqrt.(1 .- ρ .^ 2) .* z2)

    miss1 = [3, 11, 40, 77]
    miss2 = [8, 40, 55, 99]
    y1_missing = Vector{Union{Missing, Float64}}(y1)
    y2_missing = Vector{Union{Missing, Float64}}(y2)
    y1_missing[miss1] .= missing
    y2_missing[miss2] .= missing
    dat = (; y1 = y1_missing, y2 = y2_missing, x)

    form = bf(
        mu1 = @formula(y1 ~ x),
        mu2 = @formula(y2 ~ x),
        sigma1 = @formula(sigma1 ~ 1),
        sigma2 = @formula(sigma2 ~ 1),
        rho12 = @formula(rho12 ~ 1),
    )
    mc = miss_control(rule = :drmtmb, response = "include")

    fit_kw = drm(form; family = biv_gaussian(), data = dat, missing = mc)
    fit_pos = drm(form, biv_gaussian(); data = dat, missing = mc)
    fit_native = drm(form, Gaussian(); data = dat,
                     missing = miss_control(response = "include"))

    @test coef(fit_kw) ≈ coef(fit_pos)
    @test coef(fit_kw) ≈ coef(fit_native)
    @test loglik(fit_kw) ≈ loglik(fit_pos)
    @test loglik(fit_kw) ≈ loglik(fit_native)
    @test nobs(fit_kw) == nobs(fit_pos) == nobs(fit_native)

    @test length(fitted(fit_kw)[:mu1]) == n
    @test length(fitted(fit_pos)[:mu1]) == n
    @test fitted(fit_kw)[:mu1] ≈ fitted(fit_pos)[:mu1]
    @test fitted(fit_kw)[:mu2] ≈ fitted(fit_pos)[:mu2]
    @test all(isnan, residuals(fit_kw)[:mu1][miss1])
    @test all(isnan, residuals(fit_pos)[:mu1][miss1])
    @test all(isnan, residuals(fit_kw)[:mu2][miss2])
    @test all(isnan, residuals(fit_pos)[:mu2][miss2])
end
# refs #1969: prior `weights` (and the other `drm` entry keywords) must reach the fitter on both
# public `biv_gaussian()` spellings, exactly as on `Gaussian()`.
@testset "biv_gaussian weights and control match Gaussian() (refs #1969)" begin
    rng = MersenneTwister(20261231)
    n = 120
    x = randn(rng, n)
    dat = (; y1 = 0.4 .+ 0.5 .* x .+ 0.5 .* randn(rng, n),
             y2 = -0.1 .+ 0.3 .* x .+ 0.7 .* randn(rng, n), x)
    w = [isodd(i) ? 2.0 : 0.5 for i in 1:n]
    form = bf(
        mu1 = @formula(y1 ~ x),
        mu2 = @formula(y2 ~ x),
        sigma1 = @formula(sigma1 ~ 1),
        sigma2 = @formula(sigma2 ~ 1),
        rho12 = @formula(rho12 ~ 1),
    )

    native = drm(form, Gaussian(); data = dat, weights = w)
    unweighted = drm(form, Gaussian(); data = dat)
    @test !isapprox(loglik(native), loglik(unweighted))

    fit_kw = drm(form; family = biv_gaussian(), data = dat, weights = w)
    fit_pos = drm(form, biv_gaussian(); data = dat, weights = w)
    for fit in (fit_kw, fit_pos)
        @test coef(fit) ≈ coef(native)
        @test loglik(fit) ≈ loglik(native)
        @test control_info(fit).weights == w
    end

    ctl = DRMControl(se = false)
    native_se = drm(form, Gaussian(); data = dat, control = ctl)
    pos_se = drm(form, biv_gaussian(); data = dat, control = ctl)
    @test coef(pos_se) ≈ coef(native_se)
    @test control_info(pos_se).se == control_info(native_se).se
end
