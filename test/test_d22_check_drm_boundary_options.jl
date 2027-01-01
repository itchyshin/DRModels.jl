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
                       reference_scales=Dict{Symbol,Float64}(), at_boundary=false))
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
            @test check.reference_scales[:g] ≈ reference_scale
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

    @testset "Random effect on sigma: its SD is on the log scale" begin
        g = repeat(string.(1:12); inner=8)
        b = repeat(range(-1.0, 1.0; length=12); inner=8)
        y_s = 1.0 .+ 0.5 .* x .+ exp.(b) .* randn(rng, n)
        f = bf(@formula(y_s ~ 1 + x), @formula(sigma ~ 1 + (1 | g)))
        fit1 = drm(f, Gaussian(); data=(; y_s, x, g))
        fit10 = drm(f, Gaussian(); data=(; y_s = 10 .* y_s, x, g))
        sd1 = only(values(DRModels.re_sd(fit1)))
        for (fit, threshold) in ((fit1, 2sd1), (fit10, 2sd1), (fit1, sd1 / 2), (fit10, sd1 / 2))
            check = check_drm(fit; sd_boundary=threshold).sd_boundary_check
            @test check.reference_scales == Dict(:g_logsigma => 1.0)
            @test check.min_scaled_sd ≈ sd1 rtol=1e-3
            @test check.at_boundary === (threshold > sd1)
        end
    end

    @testset "Two-response (1 | p | g): each SD in the units of its own response" begin
        g = repeat(string.(1:16); inner=6)
        u = repeat(randn(rng, 16); inner=6)
        y1 = 1.0 .+ 0.4 .* x .+ u .+ randn(rng, n)
        y2 = -0.5 .+ 0.2 .* x .+ 0.6 .* u .+ randn(rng, n)
        f = bf(; mu1=@formula(y1 ~ 1 + x + (1 | p | g)), mu2=@formula(y2 ~ 1 + x + (1 | p | g)),
               sigma1=@formula(sigma1 ~ 1), sigma2=@formula(sigma2 ~ 1), rho12=@formula(rho12 ~ 1))
        checks = map((1.0, 1e4)) do k
            fit = drm(f, Gaussian(); data=(; y1 = k .* y1, y2, x, g))
            check = check_drm(fit; sd_boundary=0.01).sd_boundary_check
            @test check.reference_scales[:g_mu1] ≈ std(k .* y1)
            @test check.reference_scales[:g_mu2] ≈ std(y2)
            check
        end
        @test checks[2].min_scaled_sd ≈ checks[1].min_scaled_sd rtol=1e-3
        @test checks[2].at_boundary === checks[1].at_boundary
    end

    @testset "rho check reads a fitted :cor block (mu and sigma, and intercept with slope)" begin
        rng_c = MersenneTwister(1866)
        G, m = 60, 12
        g = repeat(1:G, inner=m)
        x = randn(rng_c, G * m)
        u = randn(rng_c, G)
        # one shared group effect in the mean and in log sigma: the group correlation runs to 1
        y1 = 0.5 .+ 0.4 .* x .+ 0.8 .* u[g] .+ exp.(-0.5 .+ 0.5 .* u[g]) .* randn(rng_c, G * m)
        # two separate effects: an interior correlation
        v = 0.5 .* u .+ sqrt(0.75) .* randn(rng_c, G)
        y2 = 0.5 .+ 0.4 .* x .+ 0.8 .* u[g] .+ exp.(-0.5 .+ 0.4 .* v[g]) .* randn(rng_c, G * m)
        musig = bf(@formula(y ~ 1 + x + (1 | p | g)), @formula(sigma ~ 1 + (1 | p | g)))
        slope = bf(@formula(y ~ 1 + x), @formula(sigma ~ 1 + (1 + x | g)))
        ys = 0.5 .+ 0.4 .* x .+ exp.(-0.5 .+ 0.4 .* u[g] .+ 0.3 .* v[g] .* x) .* randn(rng_c, G * m)
        for (f, y, method) in ((musig, y1, :ML), (musig, y2, :ML), (musig, y2, :REML), (slope, ys, :ML))
            fit = drm(f, Gaussian(); data=(; y, x, g), method)
            rho = abs(tanh(only(coef(fit, :cor))))
            baseline = check_drm(fit)
            report = check_drm(fit; rho_boundary=0.9)
            test_report_only(report, baseline, (:rho_boundary_check,))
            check = report.rho_boundary_check
            @test check.checked
            @test check.max_abs_rho ≈ rho
            @test check.at_boundary === (rho > 0.9)
        end
        fit = drm(musig, Gaussian(); data=(; y=y1, x, g))
        @test check_drm(fit; rho_boundary=0.9).rho_boundary_check.at_boundary
    end

    @testset "rho check reads correlations kept outside vc: sd() regression on a correlated block" begin
        rng_q = MersenneTwister(2030)
        G, m = 40, 12
        g = repeat(1:G, inner=m); h = repeat(1:m, outer=G)
        x = randn(rng_q, G * m); z = randn(rng_q, G * m)
        w = randn(rng_q, G)[g]; wh = randn(rng_q, m)[h]
        b = randn(rng_q, G); c = randn(rng_q, G); v = randn(rng_q, m)
        eta = 0.2 .+ 0.3 .* x .+ 0.8 .* b[g] .+ 0.6 .* (0.9 .* b[g] .+ 0.44 .* c[g]) .* x .+
              0.4 .* c[g] .* z .+ 0.5 .* v[h]
        y = eta .+ 0.7 .* randn(rng_q, G * m)
        yb = Float64.(rand(rng_q, G * m) .< 1 ./ (1 .+ exp.(-eta)))
        data = (; y, yb, x, z, w, wh, g, h)

        function test_rho(fit, rhos)
            baseline = check_drm(fit)
            report = check_drm(fit; rho_boundary=0.9)
            test_report_only(report, baseline, (:rho_boundary_check,))
            check = report.rho_boundary_check
            @test check.checked
            @test check.max_abs_rho ≈ maximum(abs, rhos)
            @test check.at_boundary === (maximum(abs, rhos) > 0.9)
        end
        offdiag(theta) = (R = DRModels._q34_corr_from_theta(theta);
                          [R[i, j] for i in axes(R, 1) for j in 1:(i - 1)])

        # Binomial, three coefficients: `fit.scales[:corpars]`
        fit = drm(bf(@formula(yb ~ x + z + (1 + x + z | g)), @formula(sd(g, coef(x)) ~ w)),
                  Binomial(); data, nq=3, g_tol=1e-5)
        test_rho(fit, fit.scales[:corpars])
        # Gaussian, three coefficients: `theta(...)` coordinates in `:recov`
        fit = drm(bf(@formula(y ~ x + z + (1 + x + z | g)), @formula(sd(g, coef(x)) ~ w)),
                  Gaussian(); data)
        test_rho(fit, offdiag(coef(fit, :recov)))
        # Gaussian, a correlated block beside a crossed term
        fit = drm(bf(@formula(y ~ x + (1 + x | g) + (1 | h)), @formula(sd(h) ~ wh)), Gaussian(); data)
        test_rho(fit, offdiag(coef(fit, :recov)))
        # Gaussian, two correlated blocks: `:recov_g` and `:recov_h`
        fit = drm(bf(@formula(y ~ x + z + (1 + x | g) + (1 + z | h)), @formula(sd(h, coef(z)) ~ wh)),
                  Gaussian(); data)
        test_rho(fit, vcat(offdiag(coef(fit, :recov_g)), offdiag(coef(fit, :recov_h))))
    end

    @testset "rho check reads a recov correlation that vc refuses" begin
        rho = 0.99
        theta = [0.1, 0.2, -0.5, 0.3, -0.7, atanh(rho / DRModels._Q2_RHO_BOUND)]
        fit = DRModels.DrmFit(DRModels.Poisson(),
            [:mu => 1:2, :sd_intercept => 3:4, :sd_slope => 5:5, :recov => 6:6],
            [:mu => ["(Intercept)", "x"], :sd_intercept => ["(Intercept)", "z"],
             :sd_slope => ["(Intercept)"], :recov => ["g:atanh_rho"]],
            theta, [i == j ? 0.01 : 0.0 for i in 1:6, j in 1:6], -10.0, 10, true,
            Dict(:mu => fill(1.0, 10)), Dict(:mu => Float64.(0:9)), Dict{Symbol,Vector{Float64}}())
        fit = DRModels._withnll(fit, t -> 10.0 + sum(abs2, t .- theta) / 2, (gr, t) -> (gr .= t .- theta))
        check = check_drm(fit; rho_boundary=0.98).rho_boundary_check
        @test check.checked
        @test check.max_abs_rho ≈ rho
        @test check.at_boundary
    end
end
