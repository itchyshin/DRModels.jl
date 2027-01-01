# #1050 (Poisson and Binomial fixed-effect routes): `converged` is the unit-free
# Newton step in SE units plus the iteration-cap check, not Optim's absolute
# `g_tol = 1e-8` gradient test. A predictor scaled up moves the gradient with it,
# so the same stationary fit stalls above the absolute bar, reads unconverged,
# and a bootstrap replicate on it is dropped.
# Counts on Totoro (Julia 1.12.6), seeds 1:20, x scaled by 1e7 (Poisson) or 1e6
# (Binomial): unconverged on main 17 of 20 (Poisson), 12 of 20 (Binomial); with
# this change 0 of 20 and 1 of 20 (rep 12, which is left out below).
using DRModels
using Test, Random
import Distributions

function _gen_1050_cb(rep, scale; n = 200)
    Random.seed!(rep)
    x0 = randn(n)
    x = x0 .* scale
    y = Float64.([rand(Distributions.Poisson(exp(0.3 + 0.4 * v))) for v in x0])
    s = Float64.([rand(Distributions.Binomial(20, 1 / (1 + exp(-(0.2 + 0.8 * v))))) for v in x0])
    return (; y, s, fail = 20 .- s, x)
end

@testset "#1050 Poisson/Binomial unit-free converged flag" begin
    # Poisson, x * 1e7: every rep is the same stationary fit as at x * 1.
    for rep in 1:5
        d = _gen_1050_cb(rep, 1e7)
        d1 = _gen_1050_cb(rep, 1.0)
        fp = drm(bf(@formula(y ~ x)), Poisson(); data = (; y = d.y, x = d.x))
        fp1 = drm(bf(@formula(y ~ x)), Poisson(); data = (; y = d1.y, x = d1.x))
        @test fp.converged
        @test fp1.converged
        @test isapprox(fp.loglik, fp1.loglik; rtol = 1e-8)
    end

    # Binomial, x * 1e6 (reps that main reads unconverged).
    for rep in (1, 4, 5, 6)
        d = _gen_1050_cb(rep, 1e6)
        fb = drm(bf(@formula(cbind(s, fail) ~ x)), Binomial(); data = (; d.s, d.fail, d.x))
        @test fb.converged
    end

    # A bootstrap replicate on the scaled fit is not dropped as unconverged.
    d = _gen_1050_cb(1, 1e7)
    data = (; y = d.y, x = d.x)
    fit = drm(bf(@formula(y ~ x)), Poisson(); data)
    boot = bootstrap_result(fit; data, B = 20, rng = MersenneTwister(7), failures = :skip)
    @test boot.failed == 0

    # A truncated fit still reports unconverged: `g_tol = 1e6` stops at the start.
    @test !drm(bf(@formula(y ~ x)), Poisson(); data, g_tol = 1e6).converged
end

@testset "#1050 a fit that converges on its last allowed iteration is converged" begin
    # Optim sets `iteration_limit_reached` whenever the iteration count equals the
    # limit, also when its own stopping rule fired on that iteration. `maxit = N`,
    # with N the iterations the default fit takes, is the same fit and must read
    # converged; a limit below N is a capped fit.
    d = _gen_1050_cb(1, 1.0)
    for (f, fam) in ((bf(@formula(y ~ x)), Poisson()),
                     (bf(@formula(cbind(s, fail) ~ x)), Binomial()))
        f0 = drm(f, fam; data = d)
        N = niterations(f0)
        @test f0.converged && N > 2
        fN = drm(f, fam; data = d, control = DRMControl(maxit = N))
        @test niterations(fN) == N
        @test coef(fN) == coef(f0)
        @test fN.converged
        @test !drm(f, fam; data = d, control = DRMControl(maxit = N - 2)).converged
    end

    # Capped with SEs off: neither the covariance nor the flag reads the Hessian,
    # so it is not formed; the fit is unconverged with a NaN covariance.
    for (f, fam) in ((bf(@formula(y ~ x)), Poisson()),
                     (bf(@formula(cbind(s, fail) ~ x)), Binomial()))
        fc = drm(f, fam; data = d, control = DRMControl(maxit = 1, se = false))
        @test !fc.converged
        @test all(isnan, vcov(fc))
        # SEs off but not capped: the flag still needs the Hessian.
        fs = drm(f, fam; data = d, control = DRMControl(se = false))
        @test fs.converged
        @test all(isnan, vcov(fs))
    end
end

@testset "#1050 Poisson/Binomial random intercept: scaled predictor stays converged" begin
    function gen(rep, scale; G = 30, m = 10)
        Random.seed!(rep); n = G * m
        g = repeat(1:G, inner = m); x0 = randn(n)
        b = 0.6 .* randn(G); η = 0.2 .+ 0.5 .* x0 .+ b[g]
        y = Float64.([rand(Distributions.Poisson(exp(v))) for v in η])
        s = Float64.([rand(Distributions.Binomial(10, 1 / (1 + exp(-v)))) for v in η])
        return (; y, s, fail = 10 .- s, x = x0 .* scale, g)
    end
    for (f, fam) in ((bf(@formula(y ~ x + (1 | g))), Poisson()),
                     (bf(@formula(cbind(s, fail) ~ x + (1 | g))), Binomial())), rep in 1:3
        fit = drm(f, fam; data = gen(rep, 1e7))
        fit1 = drm(f, fam; data = gen(rep, 1.0))
        @test fit.converged
        @test fit.loglik ≈ fit1.loglik rtol = 1e-8
        @test coef(fit)[2] * 1e7 ≈ coef(fit1)[2] rtol = 1e-5
    end
end
