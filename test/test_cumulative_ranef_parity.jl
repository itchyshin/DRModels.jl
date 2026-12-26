# test_cumulative_ranef_parity.jl — Parity & regression suite for CumulativeLogit()
# random-effect routes:
# 1. `re_ord_int_s2` (main2 unbalanced 12-group fixture, marginal = :Laplace & :LA):
#    convergence, exact log-likelihood, positive-definite Hessian, and independent
#    central-FD observed-information verification of all SEs including cutpoints
#    (`theta1..3`, which the R scorecard driver emitted as NA on R's side).
# 2. Sibling `_fit_cumulative_ranef` and `_fit_cumulative_slope_ranef` honour `se = false`
#    without running `_vcov_from_hessian` or emitting singular-Hessian warnings.
# 3. `_fit_cumulative_crossed_laplace` isolates its 1-component warm-start fits via
#    `_starting_fit` + `se = false` (no leaked `flat_coordinates` guard warnings) and
#    silences intermediate Nelder-Mead trial clamp warnings while keeping the final warning.
# 4. `_optimize_cumulative_re` recovers via BackTracking when L-BFGS throws AssertionError.
module TestCumulativeRanefParity

using DRModels
using Test
using DelimitedFiles: readdlm
using ForwardDiff
using LinearAlgebra
using Logging
using Random

const _S2_CSV = joinpath(@__DIR__, "parity", "fixtures", "cumlogit-mu-ranef-polish", "data.csv")

function _load_s2()
    raw, _ = readdlm(_S2_CSV, ','; header = true)
    return (g = string.(raw[:, 1]),
            x = Float64[parse(Float64, string(v)) for v in raw[:, 2]],
            f = string.(raw[:, 3]),
            y = Float64[parse(Float64, string(v)) for v in raw[:, 4]])
end

function _central_fd_hessian(f, x; h = 1e-4)
    p = length(x)
    H = zeros(p, p)
    f0 = f(x)
    for i in 1:p
        ei = zeros(p); ei[i] = h
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / (h^2)
        for j in (i + 1):p
            ej = zeros(p); ej[j] = h
            v = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h^2)
            H[i, j] = v
            H[j, i] = v
        end
    end
    return Symmetric(H)
end

@testset "re_ord_int_s2 parity and observed-information SE verification" begin
    d = _load_s2()

    @testset "marginal = :Laplace matches R logLik and independent FD SEs (including cutpoints)" begin
        fit = drm(bf(@formula(y ~ x + f + (1 | g))), CumulativeLogit();
                  data = d, marginal = :Laplace)

        @test fit.converged
        @test is_converged(fit)
        @test convergence_status(fit) === :converged
        @test fit.marginal === :Laplace

        # R scorecard (drmTMB) logLik and parameter estimates on main2
        @test loglik(fit) ≈ -319.743921840917 atol = 1e-9
        @test coef(fit)[1:5] ≈ [0.505678901349344, -0.305352492953781,
                                -1.09852815093583, 0.176440641932913,
                                -0.0653236955300743] atol = 1e-6
        @test re_sd(fit)[:g] ≈ 0.147095266204811 rtol = 1e-5

        # Stationarity and positive-definite Hessian
        g = ForwardDiff.gradient(fit.nll, fit.theta)
        @test maximum(abs, g) < 1e-8
        H_ad = Symmetric(ForwardDiff.hessian(fit.nll, fit.theta))
        @test minimum(eigvals(H_ad)) > 0

        # Independent central-FD observed information check on ALL 6 SEs (incl. theta1..3)
        H_fd = _central_fd_hessian(fit.nll, fit.theta; h = 1e-4)
        V_fd = inv(H_fd)
        se_fit = stderror(fit)
        se_fd = sqrt.(diag(V_fd))
        @test all(isfinite, se_fit)
        @test all(>(0), se_fit)
        # Cutpoint SEs (indices 3, 4, 5) and fixed effects (1, 2) agree to < 1e-5 relative
        @test se_fit[1:5] ≈ se_fd[1:5] rtol = 1e-5
        # Log-SD SE (index 6) agrees to < 1e-4 relative
        @test se_fit[6] ≈ se_fd[6] rtol = 1e-4
    end

    @testset "marginal = :LA (41-node AGHQ) converges with FD-verified SEs" begin
        fit = drm(bf(@formula(y ~ x + f + (1 | g))), CumulativeLogit(); data = d)
        @test is_converged(fit)
        @test convergence_status(fit) === :converged
        @test fit.marginal === :LA
        H_fd = _central_fd_hessian(fit.nll, fit.theta; h = 1e-4)
        se_fit = stderror(fit)
        se_fd = sqrt.(diag(inv(H_fd)))
        @test all(isfinite, se_fit)
        @test se_fit[1:5] ≈ se_fd[1:5] rtol = 1e-5
        @test se_fit[6] ≈ se_fd[6] rtol = 1e-4
    end
end

@testset "CumulativeLogit ranef and slope routes honour se = false cleanly" begin
    d = _load_s2()

    # Random intercept: se = false preserves estimates and logLik, skips vcov cleanly
    for m in (:Laplace, :LA)
        f1 = drm(bf(@formula(y ~ x + f + (1 | g))), CumulativeLogit(); data = d, marginal = m)
        f0 = @test_logs drm(bf(@formula(y ~ x + f + (1 | g))), CumulativeLogit();
                            data = d, marginal = m, se = false)
        @test coef(f0) == coef(f1)
        @test loglik(f0) == loglik(f1)
        @test all(isnan, vcov(f0))
        @test f0.uncertainty === :skipped
        @test convergence_status(f0) === :converged
    end

    # Independent random slope at zero-SD boundary: se = false must NOT emit singular-Hessian warning
    f_slope_se = @test_logs (:warn, r"Hessian is numerically singular") match_mode = :any drm(
        bf(@formula(y ~ x + f + (0 + x | g))), CumulativeLogit(); data = d)
    f_slope_nose = @test_logs drm(
        bf(@formula(y ~ x + f + (0 + x | g))), CumulativeLogit(); data = d, se = false)
    @test coef(f_slope_nose) == coef(f_slope_se)
    @test loglik(f_slope_nose) == loglik(f_slope_se)
    @test all(isnan, vcov(f_slope_nose))
    @test f_slope_nose.uncertainty === :skipped
end

@testset "CumulativeLogit crossed warm-start guard isolation and quiet intermediate profile" begin
    d = _load_s2()
    # Add a second grouping factor `h` with no true effect so its 1-component warm-start fit
    # sits on the zero-SD boundary (previously leaked flat_coordinates = [6] into the crossed fit
    # and spammed ~100 clamp warnings during Nelder-Mead).
    rng = MersenneTwister(20261226)
    h = ["m$(rand(rng, 1:5))" for _ in eachindex(d.y)]
    dc = merge(d, (; h))

    logs, fit = Test.collect_test_logs() do
        drm(bf(@formula(y ~ x + f + (1 | g) + (1 | h))), CumulativeLogit(); data = dc)
    end
    msgs = [string(l.message) for l in logs]
    # No leaked singular-Hessian warning from the discarded 1-component warm-start fit
    @test !any(m -> occursin("Hessian is numerically singular", m), msgs)
    # At most one sparse-Laplace clamp warning (from the final fit, never from Nelder-Mead trials)
    clamp_warns = count(m -> occursin("ended at a clamp inside the likelihood", m), msgs)
    @test clamp_warns <= 1
    # Cutpoint SEs (indices 5, 6, 7) are all finite and positive
    se_cuts = stderror(fit)[5:7]
    @test all(isfinite, se_cuts) && all(>(0), se_cuts)
end

@testset "_optimize_cumulative_re recovers from first-pass AssertionError" begin
    # Force an AssertionError on the first evaluation inside HagerZhang (only on non-BackTracking
    # or first call sequence), then succeed smoothly on BackTracking fallback.
    thrown = Ref(false)
    function flaky(x)
        if !thrown[] && norm(x .- [2.0, -1.0]) > 0.1
            thrown[] = true
            throw(AssertionError("synthetic HagerZhang non-finite probe"))
        end
        return (x[1] - 0.5)^2 + 2.0 * (x[2] + 0.25)^2
    end
    res, iters = DRModels._optimize_cumulative_re(flaky, [2.0, -1.0], 1e-8)
    @test thrown[]
    @test DRModels.Optim.minimizer(res) ≈ [0.5, -0.25] atol = 1e-6
    @test iters > 0
end

end # module
