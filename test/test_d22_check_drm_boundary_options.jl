using Test
using Random
using Statistics: std
using DRModels
using StatsModels: @formula

@testset "D22: check_drm boundary options" begin
    function test_report_only(report, baseline, added)
        @test keys(report) == (keys(baseline)..., added...)
        original = report[keys(baseline)]
        @test typeof(original) === typeof(baseline)
        @test isequal(original, baseline)
        @test report.convergence_status === baseline.convergence_status
        @test report.converged === baseline.converged
        @test report.ok === baseline.ok
    end

    rng = MersenneTwister(22)
    n = 96
    x = randn(rng, n)
    y = 1.0 .+ 0.5 .* x .+ randn(rng, n)

    @testset "Fixed effects and threshold validation" begin
        fit = drm(bf(@formula(y ~ 1 + x), @formula(sigma ~ 1)), Gaussian(); data=(; y, x))
        baseline = check_drm(fit)
        test_report_only(check_drm(fit; grad_tol=1e-3), baseline, ())
        test_report_only(check_drm(fit; rho_boundary=nothing, sd_boundary=nothing), baseline, ())
        @test !haskey(baseline, :rho_boundary_check)
        @test !haskey(baseline, :sd_boundary_check)

        for threshold in (0.0, 1.0, -0.1, NaN, Inf)
            @test_throws ArgumentError check_drm(fit; rho_boundary=threshold)
        end
        for threshold in (0.0, -1e-4, NaN, Inf)
            @test_throws ArgumentError check_drm(fit; sd_boundary=threshold)
        end

        report = check_drm(fit; rho_boundary=0.9, sd_boundary=0.01)
        test_report_only(report, baseline, (:rho_boundary_check, :sd_boundary_check))
        @test isequal(report.rho_boundary_check,
                      (threshold=0.9, checked=false, max_abs_rho=NaN, at_boundary=false))
        @test isequal(report.sd_boundary_check,
                      (threshold=0.01, checked=false, min_scaled_sd=NaN,
                       reference_scale=std(fit.obs[:mu]), at_boundary=false))
    end

    @testset "Gaussian random intercept SD" begin
        g = repeat(string.(1:8); inner=12)
        intercept = repeat(range(-3.0, 3.0; length=8); inner=12)
        y_re = y .+ intercept
        fit = drm(bf(@formula(y_re ~ 1 + x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data=(; y_re, x, g))
        baseline = check_drm(fit)
        reference_scale = std(fit.obs[:mu])
        min_scaled_sd = minimum(values(DRModels.re_sd(fit))) / reference_scale
        @test 1e-8 < min_scaled_sd < 100.0

        for (threshold, at_boundary) in ((1e-8, false), (100.0, true), (min_scaled_sd, false))
            report = check_drm(fit; sd_boundary=threshold)
            test_report_only(report, baseline, (:sd_boundary_check,))
            check = report.sd_boundary_check
            @test check.threshold === threshold
            @test check.checked === true
            @test check.reference_scale ≈ reference_scale
            @test check.min_scaled_sd ≈ min_scaled_sd
            @test check.at_boundary === at_boundary
        end
    end

    @testset "Bivariate Gaussian residual correlation" begin
        z = randn(rng, n)
        y1 = 1.0 .+ 0.4 .* x .+ z
        y2 = -0.5 .+ 0.2 .* x .- 0.7 .* z .+ sqrt(1 - 0.7^2) .* randn(rng, n)
        fit = drm(bf(; mu1=@formula(y1 ~ 1 + x), mu2=@formula(y2 ~ 1 + x), sigma1=@formula(sigma1 ~ 1), sigma2=@formula(sigma2 ~ 1), rho12=@formula(rho12 ~ 1)),
                  Gaussian(); data=(; y1, y2, x))
        baseline = check_drm(fit)
        correlations = DRModels.corpairs(fit)
        @test all(<(0.0), correlations)
        max_abs_rho = maximum(abs, correlations)
        @test 0.0 < max_abs_rho < 1.0

        for (threshold, at_boundary) in ((max_abs_rho / 2, true),
                                         ((1 + max_abs_rho) / 2, false),
                                         (max_abs_rho, false))
            report = check_drm(fit; rho_boundary=threshold)
            test_report_only(report, baseline, (:rho_boundary_check,))
            check = report.rho_boundary_check
            @test check.threshold === threshold
            @test check.checked === true
            @test check.max_abs_rho ≈ max_abs_rho
            @test check.at_boundary === at_boundary
        end
    end
end
