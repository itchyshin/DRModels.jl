# re_sd() and vc() on a Gaussian `(1 + x | g) + (1 | h)` fit. These fits keep each SD as a one-coefficient
# `sdtarget_<hex>` block and the correlation as a `theta(...)` block, so both accessors took them for
# an `sd(group) ~ ...` regression and refused with a message about a formula the user never wrote.
# They now return the SDs and the correlation, in the shape used for `(1 + x | g)` and `(1 | g) + (1 | h)`.
#
# The data below are literal (simulated in R, seed 4). drmTMB 0.9.0, ML, `y ~ x + (1 + x | g) + (1 | h)`,
# `sigma ~ 1`: logLik -120.585949044, sigma 0.6206266268, SD(Intercept | g) 0.5146352261,
# SD(x | g) 0.7237400070, SD(1 | h) 0.7127344656, cor((Intercept), x | g) -0.3461562160.
using DRModels, Test, Logging, LinearAlgebra

@testset "re_sd / vc: Gaussian (1 + x | g) + (1 | h)" begin
    y = [
        2.73, -0.33, 2.16, 2.1, -0.06, 1, 1.9, 3.15, 1.94, 1.11, 3.28, 1.79,
        -0.47, -1.23, 0.88, 3.06, -0.66, -0.14, 1.26, 1.72, 3.09, 3.49, -0.23, 1.48,
        0.69, 1.8, 0.93, 0.14, -2.61, 1.86, -1.82, 2.45, 2.09, 0.54, -0.33, -0.87,
        0.24, 0.82, -0.75, 2.87, 1.1, 1.04, 3.54, -0.76, 1.54, 0.84, 0.36, 1.6,
        0.77, 2.76, -0.57, 0.05, 4.05, -0.82, -0.39, 0.7, -1.79, -0.45, 2.15, 2.06,
        2.72, 2.27, 2.73, 0.53, 1.59, 2.36, 0.52, 2.13, -1.47, 0.37, 3.51, 0.34,
        0.57, 1.13, 0.03, 0.08, 1.62, 4.06, 2.58, 1.88, -0.93, 2.5, 2.49, 0.41,
        1.58, -1.61, 0.46, 1.4, 1.37, 1.41, 1.77, 3.16, 2.33, 1.69, 0.81, 0.04
    ]
    x = [
        -0.45, -1.2, 0.39, -0.52, 0.91, 0.88, -0.82, 1.54, 1.37, -0.48, 0.55, -0.86,
        -0.71, -2.1, 1.1, 0.34, 0.49, -0.93, -1.43, 0.98, -1.55, 0.02, -0.77, -0.23,
        -0.27, 1.8, -0.48, -0.59, -2.26, 1.68, 0.07, -0.44, 0.63, -0.8, -1.13, -1.03,
        0.07, 0.38, -1.62, 1.9, -0.72, 0.38, 0.44, 0.26, -0.18, -0.69, 0, 0.57,
        -1.21, -0.35, -0.65, -0.89, 1.48, -1.2, 1.75, 1.21, -1.55, -0.3, 1.04, -0.77,
        1.52, -2.42, 0.56, 1.11, 0.17, -0.23, -0.23, -0.25, 2.07, 1.58, -1.04, -0.01,
        -1.33, 0.15, -0.79, -0.29, 0.67, -0.14, 0.22, 1.12, -1.44, 0.63, -0.5, 1.13,
        -0.1, -1.11, 0.66, -0.04, 0.63, -0.94, -0.36, -0.05, -0.35, -0.36, 0.4, -0.98
    ]
    g = [
        "g08", "g11", "g03", "g03", "g07", "g12", "g03", "g06", "g05", "g10", "g03", "g08",
        "g06", "g02", "g08", "g01", "g04", "g11", "g03", "g11", "g05", "g02", "g12", "g05",
        "g06", "g05", "g01", "g06", "g11", "g05", "g04", "g01", "g08", "g12", "g06", "g11",
        "g04", "g12", "g12", "g05", "g09", "g02", "g10", "g04", "g08", "g10", "g02", "g10",
        "g11", "g06", "g11", "g11", "g10", "g06", "g01", "g04", "g02", "g04", "g03", "g01",
        "g07", "g07", "g05", "g08", "g05", "g08", "g04", "g10", "g01", "g08", "g01", "g04",
        "g01", "g12", "g04", "g04", "g02", "g05", "g11", "g10", "g12", "g02", "g05", "g01",
        "g07", "g11", "g01", "g11", "g02", "g01", "g03", "g07", "g05", "g09", "g03", "g12"
    ]
    h = [
        "h4", "h4", "h4", "h1", "h3", "h3", "h1", "h5", "h2", "h1", "h1", "h3",
        "h3", "h1", "h4", "h1", "h5", "h4", "h1", "h2", "h1", "h1", "h2", "h3",
        "h2", "h2", "h5", "h3", "h5", "h2", "h2", "h3", "h5", "h4", "h3", "h5",
        "h3", "h5", "h4", "h2", "h5", "h2", "h1", "h4", "h4", "h3", "h4", "h4",
        "h1", "h1", "h2", "h3", "h1", "h2", "h5", "h2", "h2", "h5", "h2", "h2",
        "h3", "h1", "h5", "h3", "h2", "h3", "h3", "h1", "h5", "h2", "h1", "h2",
        "h5", "h4", "h4", "h2", "h4", "h1", "h1", "h5", "h4", "h1", "h4", "h3",
        "h3", "h2", "h2", "h4", "h2", "h3", "h3", "h1", "h1", "h4", "h3", "h4"
    ]
    d = (; y, x, g, h)
    quiet(f) = with_logger(f, NullLogger())
    fit = quiet(() -> drm(bf(@formula(y ~ x + (1 + x | g) + (1 | h)), @formula(sigma ~ 1)), Gaussian(); data = d))

    @testset "values agree with drmTMB 0.9.0" begin
        @test isapprox(loglikelihood(fit), -120.585949044; atol = 1e-4)
        sd = re_sd(fit)
        @test sort(collect(keys(sd))) == [:g_intercept, :g_slope, :h]
        @test isapprox(sd[:g_intercept], 0.5146352261; rtol = 1e-3)
        @test isapprox(sd[:g_slope], 0.7237400070; rtol = 1e-3)
        @test isapprox(sd[:h], 0.7127344656; rtol = 1e-3)
        V = vc(fit)
        @test sort(collect(keys(V))) == [:g, :h]
        @test size(V[:g]) == (2, 2) && size(V[:h]) == (1, 1)
        @test sqrt.(diag(V[:g])) ≈ [sd[:g_intercept], sd[:g_slope]]
        @test V[:h][1, 1] ≈ sd[:h]^2
        @test isapprox(V[:g][2, 1] / sqrt(V[:g][1, 1] * V[:g][2, 2]), -0.3461562160; atol = 2e-3)
        @test V[:g] ≈ transpose(V[:g])
    end

    @testset "values are the exponentiated log-SD coefficients" begin
        logsd = [only(coef(fit, p)) for (p, _) in fit.blocks if startswith(String(p), "sdtarget_")]
        @test length(logsd) == 3
        sd = re_sd(fit)
        @test exp.(logsd) ≈ [sd[:g_intercept], sd[:g_slope], sd[:h]]
    end

    @testset "same shape as the single-term fits" begin
        f1 = quiet(() -> drm(bf(@formula(y ~ x + (1 + x | g))), Gaussian(); data = d))
        @test sort(collect(keys(re_sd(f1)))) == [:g_intercept, :g_slope]
        @test size(vc(f1)[:g]) == (2, 2)
        f2 = quiet(() -> drm(bf(@formula(y ~ x + (1 | g) + (1 | h))), Gaussian(); data = d))
        @test sort(collect(keys(re_sd(f2)))) == [:g, :h]
        @test size(vc(f2)[:h]) == (1, 1)
    end

    @testset "a real sd() regression is still refused" begin
        zh = [hi in ("h1", "h2") ? 0.0 : 1.0 for hi in h]
        f = quiet(() -> drm(bf(@formula(y ~ x + (1 + x | g) + (1 | h)), @formula(sigma ~ 1),
                               @formula(sd(h) ~ z)), Gaussian(); data = (; y, x, g, h, z = zh)))
        @test_throws ArgumentError re_sd(f)
        @test_throws ArgumentError vc(f)
    end
end

@testset "convergence_status: (1 + x | g) + (1 | h) at the correlation boundary is :boundary, like (1 + x | g)" begin
    y = [1.91, 2.44, 2.24, 0.43, 0.16, 2.0, 0.48, 1.34, 0.93, 0.69, 1.15, 0.48, 1.0, 1.59, 0.29, 3.62, 1.85, 2.03, 0.87, 0.21, 0.69, 1.63, 0.53, 1.79, 1.52, 1.47, 1.25, 1.52, 2.86, 2.88, 4.02, 1.49, 1.13, 4.16, 1.41, 0.66, 2.25, 0.85, 2.73, 1.09, 1.63, 0.14, 2.32, 2.8, 2.11, 2.63, 1.65, 1.77, 1.51, 1.5, 1.2, -0.2, 2.16, 1.14, 1.46, 1.94, 4.49, 3.61, 1.05, 1.63, 1.92, 2.09, 2.17, 2.2, 1.51, 2.87, 2.26, 2.83, 3.26, 2.23, 1.27, 1.58, 2.86, 0.52, 2.83, 1.08, 0.06, 0.32, 1.06, 1.59]
    x = [0.02, 0.04, -0.11, 0.01, -2.51, -0.13, -1.53, -0.72, 0.97, -2.05, -0.92, 0.48, -0.07, -0.54, 0.16, 1.49, -0.39, 0.73, -1.28, -2.13, -1.23, -0.14, -0.93, 0.21, -1.09, 0.41, 0.02, 0.33, 0.39, 0.6, 1.5, -0.97, 1.4, 1.43, 0.84, 0.46, 0.46, 0.23, 0.17, -0.21, -1.1, -0.75, 0.63, 1.54, 1.13, 0.96, -1.66, -0.0, 0.77, -0.15, 0.82, -0.7, -0.31, 0.01, -0.0, -0.01, 1.87, 1.98, 0.83, 0.6, -0.37, -0.03, 0.32, 0.51, -0.8, 1.96, -0.13, 0.08, 0.7, 0.07, 0.2, -0.48, 0.44, -1.96, 1.76, -1.06, -2.42, -0.36, -1.26, 0.08]
    g = ["g06", "g10", "g07", "g02", "g03", "g07", "g08", "g01", "g02", "g03", "g02", "g03", "g03", "g09", "g07", "g09", "g06", "g03", "g04", "g03", "g07", "g07", "g08", "g06", "g04", "g03", "g06", "g04", "g01", "g10", "g01", "g01", "g06", "g03", "g08", "g07", "g03", "g02", "g05", "g08", "g01", "g07", "g05", "g07", "g08", "g07", "g10", "g07", "g04", "g05", "g04", "g07", "g03", "g09", "g01", "g01", "g09", "g09", "g02", "g07", "g02", "g03", "g04", "g08", "g10", "g03", "g04", "g09", "g01", "g08", "g03", "g02", "g01", "g07", "g05", "g10", "g06", "g02", "g10", "g06"]
    h = ["h1", "h5", "h5", "h3", "h1", "h2", "h5", "h4", "h2", "h4", "h2", "h3", "h3", "h4", "h3", "h3", "h2", "h3", "h2", "h1", "h5", "h3", "h3", "h4", "h4", "h3", "h3", "h2", "h1", "h2", "h1", "h1", "h1", "h5", "h4", "h1", "h5", "h2", "h5", "h3", "h2", "h3", "h3", "h4", "h2", "h5", "h5", "h5", "h2", "h2", "h4", "h3", "h1", "h1", "h1", "h2", "h2", "h3", "h4", "h2", "h2", "h5", "h5", "h5", "h2", "h4", "h5", "h1", "h4", "h3", "h2", "h4", "h1", "h4", "h1", "h4", "h2", "h2", "h5", "h2"]
    data = (; y, x, g, h)
    quiet(f) = with_logger(f, NullLogger())
    plain = quiet(() -> drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1)), Gaussian(); data))
    beside = quiet(() -> drm(bf(@formula(y ~ x + (1 + x | g) + (1 | h)), @formula(sigma ~ 1)), Gaussian(); data))
    rho(f) = (V = vc(f)[:g]; V[1, 2] / sqrt(V[1, 1] * V[2, 2]))
    @test abs(rho(plain)) > 0.98 && abs(rho(beside)) > 0.98   # both sit on the correlation boundary
    @test convergence_status(plain) === :boundary
    @test convergence_status(beside) === :boundary
end
