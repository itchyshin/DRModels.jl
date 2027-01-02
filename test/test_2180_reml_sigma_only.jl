# #2180 (left over from #1453): Gaussian REML with one ordinary random intercept on sigma and a
# fixed-effect mean, `bf(y ~ x, sigma ~ 1 + (1 | h))` with `method = :REML`. drmTMB moves beta_mu
# and beta_sigma into TMB's random block, so its restricted objective is one Laplace approximation
# over (v, beta_mu, beta_sigma), v ~ N(0, 1) the standardised sigma effects, with flat priors on
# both coefficient blocks. The pinned drmTMB restricted log-likelihood on the fixture below is
# 9.9940618080810601 (the 27 December 2026 comment on #1453).
using DRModels
using Test, LinearAlgebra

@testset "Gaussian REML with only a sigma random intercept (#2180)" begin
    i = 1:189
    hi = mod.(div.(i .- 1, 9), 7) .+ 1
    x = sin.(0.73 .* i)
    e = 0.25 .* cos.(0.31 .* i) .+ 0.13 .* sin.(1.13 .* i)
    y = 1.2 .+ 0.47 .* x .+ exp.(0.6 .* cos.(hi)) .* e
    data = (; y, x, h = string.(hi))
    n = length(y)
    form = bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | h)))

    fit = drm(form, Gaussian(); data, method = :REML)

    @testset "restricted log-likelihood and estimator labels" begin
        @test estimation_method(fit) === :REML
        @test fit.converged
        @test loglik(fit) ≈ 9.9940618080810601 atol = 1e-6       # pinned drmTMB value
        @test fit.reml_loglik == loglik(fit)
        @test isfinite(fit.ml_loglik)
        @test first.(fit.blocks) == [:mu, :sigma, :resd]
        @test last(fit.coefnames[3]) == ["h_logsigma"]
        @test fit.marginal === :Laplace
    end

    # The restricted objective written out here, as in test_2008_coupled_reml_objective_at.jl:
    # w = (v[1:7], beta_mu0, beta_mu1, beta_sigma0), b = sd * v.
    function Fjoint(w, s)
        v = w[1:7]
        η = w[10] .+ s .* v[hi]
        r = y .- w[8] .- w[9] .* x
        return sum(η .+ 0.5 .* r .^ 2 .* exp.(-2 .* η)) + n / 2 * log(2π) + 0.5 * sum(abs2, v)
    end
    w_start = vcat(zeros(7), coef(fit, :mu), coef(fit, :sigma))
    function restricted_ref(α)
        F = w -> Fjoint(w, exp(α))
        w = copy(w_start)
        for _ in 1:200
            H = Symmetric(DRModels.ForwardDiff.hessian(F, w))
            δ = (H + (isposdef(H) ? 0.0 : 1 - minimum(eigvals(H))) * I) \
                DRModels.ForwardDiff.gradient(F, w)
            t = 1.0
            while !(F(w .- t .* δ) <= F(w)) && t > 1e-8
                t /= 2
            end
            w .-= t .* δ
            maximum(abs, δ) < 1e-13 && break
        end
        H = DRModels.ForwardDiff.hessian(F, w)
        return F(w) + 0.5 * logdet(cholesky(Symmetric(H))) - 1.5 * log(2π), w
    end
    α̂ = coef(fit, :resd)[1]
    ref, ŵ = restricted_ref(α̂)

    @testset "the restricted objective, its optimum and the fixed effects" begin
        @test ref ≈ -loglik(fit) atol = 1e-8
        @test coef(fit, :mu) ≈ ŵ[8:9] atol = 1e-6               # the joint-mode coefficients
        @test coef(fit, :sigma) ≈ ŵ[10:10] atol = 1e-6
        @test coef(fit, :mu) ≈ [1.2, 0.47] atol = 0.1
        # α̂ is the restricted optimum: score near 0, curvature about 10.06 (#1453 comment)
        hstep = 1e-3
        rp = first(restricted_ref(α̂ + hstep)); rm = first(restricted_ref(α̂ - hstep))
        @test abs((rp - rm) / (2hstep)) < 1e-4
        @test (rp - 2ref + rm) / hstep^2 ≈ 10.06 atol = 0.01
    end

    @testset "sigma random-intercept SD and covariance" begin
        sd_h = re_sd(fit)[:h_logsigma]
        @test sd_h ≈ exp(α̂) rtol = 1e-12
        @test isfinite(sd_h) && sd_h > 1e-4
        V = vcov(fit)
        @test size(V) == (4, 4)
        @test all(isfinite, V)
        @test isposdef(Symmetric(V))
        @test all(isfinite, stderror(fit))
    end

    @testset "convergence status and convergence_info report on the fit" begin
        @test convergence_status(fit) === :converged
        @test is_converged(fit)
        info = convergence_info(fit)
        @test info.converged
        @test info.convergence_status === :converged
        @test isempty(info.boundary_params)
        @test info.pd_hessian === true
        @test isfinite(info.max_gradient) && info.max_gradient <= 1e-3
        @test info.optimizer_code == 0
        # The stored objective is the restricted one, with the integrated coefficients inactive.
        g = DRModels._fit_objective_gradient(fit)
        @test g !== nothing
        @test all(iszero, g[1:3])
        @test abs(g[4]) < 1e-5
        # `rule` is not a keyword of `convergence_info` on main (#2180 finding); if it is added,
        # it must report this fit too.
        if hasmethod(convergence_info, Tuple{DRModels.DrmFit}, (:rule,))
            for rule in (:native, :drmtmb)
                @test convergence_info(fit; rule = rule).convergence_status === :converged
            end
        end
    end

    @testset "ML and REML on the same model" begin
        fit_ml = drm(form, Gaussian(); data, marginal = :Laplace)     # the ML Laplace objective
        @test estimation_method(fit_ml) === :ML
        @test fit_ml.coefnames == fit.coefnames
        # `fit.ml_loglik` is the ML Laplace log-likelihood at the REML estimate, which the ML fit
        # maximises, and the callable objective of the REML fit is that same ML objective.
        @test fit.ml_loglik ≈ -fit.nll(fit.theta) atol = 1e-6
        @test fit.ml_loglik <= loglik(fit_ml) + 1e-6
        # The REML estimate minimises the restricted objective; the ML estimate does not.
        @test -loglik(fit) <= first(restricted_ref(coef(fit_ml, :resd)[1])) + 1e-10
        @test coef(fit, :mu) ≈ coef(fit_ml, :mu) atol = 0.05
        @test loglik(fit) != loglik(fit_ml)
        # The default ML route (quadrature) is unchanged and still ML.
        fit_ghq = drm(form, Gaussian(); data)
        @test estimation_method(fit_ghq) === :ML
        @test fit_ghq.coefnames == fit.coefnames
    end

    @testset "other sigma random-effect shapes stay refused under REML" begin
        data2 = (; y, x, h = string.(hi), g = string.(mod.(i, 5) .+ 1))
        refuse(f) = @test_throws ArgumentError drm(f, Gaussian(); data = data2, method = :REML)
        refuse(bf(@formula(y ~ x), @formula(sigma ~ 1 + (0 + x | h))))           # sigma slope
        refuse(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | h) + (1 | g))))     # two sigma terms
        refuse(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1 + (1 | h))))     # mean RE beside it
        refuse(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | h)), @formula(sd(h, sigma) ~ 1)))
        # prior weights would change the restricted correction (#931)
        @test_throws ArgumentError drm(form, Gaussian(); data, method = :REML, weights = fill(2.0, n))
    end
end
