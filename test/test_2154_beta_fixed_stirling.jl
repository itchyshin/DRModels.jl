using Test
using Random
using SpecialFunctions: loggamma
using ForwardDiff
using DRModels

@testset "#2154 _fit_beta Stirling large-shape log-density" begin
    # Exact 256-bit BigFloat reference for Beta(mu * phi, (1 - mu) * phi) log-density
    # and its derivative with respect to eta (logit mean).
    function ref_beta_logpdf_and_deta(y, eta, lsigma)
        setprecision(BigFloat, 256) do
            yb = big(y)
            eb = big(eta)
            mu = 1 / (1 + exp(-eb))
            nu = 1 / (1 + exp(eb))
            phi = exp(-2 * big(lsigma))
            a = mu * phi
            b = nu * phi
            lp = loggamma(phi) - loggamma(a) - loggamma(b) +
                 (a - 1) * log(yb) + (b - 1) * log(1 - yb)
            # Asymptotic digamma accurate to <1e-35 for arguments > 1e5
            dig(x) = log(x) - 1 / (2x) - 1 / (12x^2) + 1 / (120x^4) - 1 / (252x^6)
            dlp_deta = -phi * (dig(a) - dig(b) - (log(yb) - log(1 - yb))) * mu * nu
            return Float64(lp), Float64(dlp_deta)
        end
    end

    @testset "fixed-effect Beta nll matches 256-bit BigFloat at large precision" begin
        # Exact tight-sigma scenario from test_2154_beta_slope_tight_sigma.jl (seed 2, noise 1e-7)
        # where Distributions.logpdf produced +0.21 to +0.50 Float64 cancellation error at phi ~ 5e13.
        Random.seed!(2)
        N = 200
        g = repeat(string.("g", 1:20), 10)
        x = randn(N)
        lev = [i <= 10 ? "a" : "b" for i in 1:N]
        y = [clamp(0.55 + 0.08 * randn() + 0.02 * x[i], 0.01, 0.99) for i in 1:N]
        z = randn(N)
        for i in 1:10
            y[i] = 0.5 + 1e-7 * z[i]
        end
        d = (; y, x, g, lev)
        f_fixed = bf(@formula(y ~ lev + x), @formula(sigma ~ lev))
        fit_fixed = drm(f_fixed, DRModels.Beta(); data = d)

        Xmu = hcat(ones(N), Float64.(lev .== "b"), x)
        Xsig = hcat(ones(N), Float64.(lev .== "b"))

        function big_nll(theta)
            bmu = theta[1:3]
            bsig = theta[4:5]
            eta_mu = DRModels._softclamp.(Xmu * bmu, -30.0, 30.0, 3.0)
            eta_sig = DRModels._softclamp.(Xsig * bsig, -15.0, 15.0, 3.0)
            s = 0.0
            for i in 1:N
                lp, _ = ref_beta_logpdf_and_deta(y[i], eta_mu[i], eta_sig[i])
                s -= lp
            end
            return s
        end

        # Near the tight-sigma optimum (mu_a ≈ 0.5, beta_x = 0) where nll ~ -356:
        # Distributions.logpdf inflated -nll by +0.21 to +0.50; Stirling matches BigFloat to < 1e-6.
        for lsig_a in (-14.5, -15.81, -15.93)
            theta_opt = [0.0, 0.2, 0.0, lsig_a, -lsig_a - 2.5]
            val_nll = fit_fixed.nll(theta_opt)
            val_big = big_nll(theta_opt)
            @test isfinite(val_nll)
            @test abs(val_nll - val_big) < 1e-5
            grad_nll = ForwardDiff.gradient(fit_fixed.nll, theta_opt)
            @test all(isfinite, grad_nll)

            # Away from optimum (huge phi * KL ~ 1e10): relative accuracy stays <= 1e-12
            theta_off = [0.0, 0.2, 0.02, lsig_a, -lsig_a - 2.5]
            @test isapprox(fit_fixed.nll(theta_off), big_nll(theta_off); atol = 1e-5, rtol = 1e-12)
        end

        # Fitted fixed-effect loglik must match exact BigFloat evaluation of its own theta
        @test abs((-fit_fixed.loglik) - big_nll(fit_fixed.theta)) < 1e-5
    end

    @testset "kernel continuity across threshold and ForwardDiff derivative accuracy" begin
        for lsigma in (-8.0, -11.0, -14.0, -15.81), y in (0.5003, 0.12, 0.93), j in (-2.5, 0.0, 1.5)
            eta = log(y / (1 - y)) + j * exp(lsigma)
            mu = DRModels._logistic(eta)
            phi = exp(-2 * lsigma)
            lp = DRModels._beta_logpdf_stable(y, eta, mu, phi)
            dlp = ForwardDiff.derivative(e -> DRModels._beta_logpdf_stable(y, e, DRModels._logistic(e), phi), eta)
            rlp, rdlp = ref_beta_logpdf_and_deta(y, eta, lsigma)
            @test abs(lp - rlp) < 1e-6
            @test abs(dlp - rdlp) < 1e-6 * exp(-lsigma)
        end

        # Continuity right across min(a, b) == 1e6 threshold (y = 0.5, mu = 0.5 => phi = 2e6)
        y = 0.5001
        eta = log(y / (1 - y)) + 1e-4
        mu = DRModels._logistic(eta)
        phi_lo = 2.0e6 * (1.0 - 1e-7)
        phi_hi = 2.0e6 * (1.0 + 1e-7)
        lp_lo = DRModels._beta_logpdf_stable(y, eta, mu, phi_lo)
        lp_hi = DRModels._beta_logpdf_stable(y, eta, mu, phi_hi)
        @test abs(lp_hi - lp_lo) < 1e-7
    end
end
