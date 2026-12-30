# Standalone regression guard for issue #955: censored / time-to-event responses
# are not supported in DRModels.jl. Checks the existing front-end rejections for
# censored-style formulas and the existing observed-rows drop behaviour when
# responses are encoded as `missing` in Gaussian() and LogNormal() fits.

using DRModels, Test

_cens_955(x) = x
_surv_955(t, s) = t

@testset "Issue #955: censored response syntax is unsupported" begin
    @test !isdefined(DRModels, :cens)
    @test !isdefined(DRModels, :Surv)

    err_pipe = try
        bf(@formula(logt | status ~ x), @formula(sigma ~ x))
        nothing
    catch e
        e
    end
    @test err_pipe isa ArgumentError
    @test occursin("plain column", err_pipe.msg)
    @test occursin("logt | status", err_pipe.msg)

    err_cens = try
        bf(@formula(logt | _cens_955(status) ~ x), @formula(sigma ~ x))
        nothing
    catch e
        e
    end
    @test err_cens isa ArgumentError
    @test occursin("plain column", err_cens.msg)
    @test occursin("_cens_955(status)", err_cens.msg)

    err_surv = try
        bf(@formula(_surv_955(time, status) ~ x), @formula(sigma ~ x))
        nothing
    catch e
        e
    end
    @test err_surv isa ArgumentError
    @test occursin("plain column", err_surv.msg)
    @test occursin("_surv_955(time, status)", err_surv.msg)

    err_dpar = try
        bf(@formula(logt ~ x), @formula(cens ~ 1))
        nothing
    catch e
        e
    end
    @test err_dpar isa ArgumentError
    @test occursin("unknown distributional parameter", err_dpar.msg)
    @test occursin("cens", err_dpar.msg)
end

@testset "Issue #955: missing responses warn and fit observed rows only" begin
    n = 24
    x = [(-11.5 + i) / 6.0 for i in 1:n]
    eps = [0.35 * sin(1.7 * i) + 0.15 * cos(2.9 * i) for i in 1:n]
    logt_full = [4.8 + 0.4 * x[i] + eps[i] for i in 1:n]
    t_full = exp.(logt_full)
    censored = [i % 6 == 0 for i in 1:n]
    keep = .!censored
    n_obs = count(keep)
    @test n_obs == 20

    y_miss = Union{Missing,Float64}[censored[i] ? missing : logt_full[i] for i in 1:n]
    fit_g_miss = @test_logs (:warn, r"4 of 24 rows have a missing/NaN response") match_mode = :any drm(
        bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data = (; y = y_miss, x))
    fit_g_cc = drm(
        bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data = (; y = logt_full[keep], x = x[keep]))
    @test is_converged(fit_g_miss)
    @test nobs(fit_g_miss) == n_obs
    @test isapprox(coef(fit_g_miss), coef(fit_g_cc); atol = 1e-12, rtol = 1e-12)
    @test isapprox(loglik(fit_g_miss), loglik(fit_g_cc); atol = 1e-12, rtol = 1e-12)

    t_miss = Union{Missing,Float64}[censored[i] ? missing : t_full[i] for i in 1:n]
    fit_ln_miss = @test_logs (:warn, r"4 of 24 rows have a missing/NaN response") match_mode = :any drm(
        bf(@formula(t ~ x), @formula(sigma ~ x)), LogNormal(); data = (; t = t_miss, x))
    fit_ln_cc = drm(
        bf(@formula(t ~ x), @formula(sigma ~ x)), LogNormal(); data = (; t = t_full[keep], x = x[keep]))
    @test is_converged(fit_ln_miss)
    @test nobs(fit_ln_miss) == n_obs
    @test isapprox(coef(fit_ln_miss), coef(fit_ln_cc); atol = 1e-12, rtol = 1e-12)
    @test isapprox(loglik(fit_ln_miss), loglik(fit_ln_cc); atol = 1e-12, rtol = 1e-12)
end
