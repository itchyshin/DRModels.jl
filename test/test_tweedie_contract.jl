# Tweedie() contract suite: the density's exact-zero mass and normalisation, every
# input refusal in `drm(..., Tweedie())` with its message, the accessor contract on
# a small fixed-effect fit, and the degenerate-response behaviour as it stands today.
# Complements test_tweedie.jl (recovery only) and the ranef / aghq / crossed files
# (random effects only). Test-only: no src/ change.
using DRModels
using Test, Random, Statistics, LinearAlgebra
import Distributions
using QuadGK: quadgk

function _rtweedie_contract(μ, φ, p)
    λ = μ^(2 - p) / (φ * (2 - p)); γ = φ * (p - 1) * μ^(p - 1); sh = (2 - p) / (p - 1)
    N = rand(Distributions.Poisson(λ))
    N == 0 ? 0.0 : rand(Distributions.Gamma(N * sh, γ))
end

@testset "Tweedie contract" begin

    @testset "density: series window does not allocate (Float64)" begin
        bytes = @allocated for _ in 1:1000
            DRModels._logpdf_tweedie(1.2, 2.0, 1.5, 1.5)
        end
        @test bytes ÷ 1000 < 8192
    end

    @testset "density: point mass at 0 and normalisation" begin
        μ, φ = 2.0, 1.5
        for p in (1.2, 1.5, 1.9)
            mass0 = -μ^(2 - p) / (φ * (2 - p))
            @test DRModels._logpdf_tweedie(0.0, μ, φ, p) ≈ mass0 atol = 1e-12
            # P(y = 0) + ∫_0^∞ f(y) dy = 1; split the range so the quadrature
            # resolves the peak (mean μ) and the tail.
            cont = sum(first(quadgk(y -> exp(DRModels._logpdf_tweedie(y, μ, φ, p)), a, b;
                                    rtol = 1e-8)) for (a, b) in
                       ((0.0, 0.5), (0.5, 2.0), (2.0, 8.0), (8.0, 40.0), (40.0, Inf)))
            @test exp(mass0) + cont ≈ 1 atol = 1e-4
        end
    end

    @testset "refusals" begin
        Random.seed!(11)
        n = 60
        x = randn(n); g = repeat(1:6, inner = 10); h = repeat(1:5, 12)
        v = fill(0.1, n)
        y = abs.(randn(n)) .+ 0.1
        data = (; y, x, g, h, v, species = g, id = g, site = g)

        @test_throws ErrorException(
            "Tweedie() requires non-negative responses (zeros allowed)") drm(
            bf(@formula(y ~ x)), Tweedie(); data = merge(data, (; y = vcat(-0.5, y[2:end]))))

        @test_throws r"does not support meta_V" drm(
            bf(@formula(y ~ x + meta_V(v))), Tweedie(); data = data)

        for pname in (:sigma, :nu)
            f = pname === :sigma ?
                bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | g))) :
                bf(@formula(y ~ x), @formula(nu ~ 1 + (1 | g)))
            @test_throws r"not implemented for `sigma`/`nu`" drm(f, Tweedie(); data = data)
        end

        # a bare phylo/relmat intercept is supported; without its tree / K it is refused by name
        @test_throws r"phylo\(1 \| species\) needs `tree" drm(
            bf(@formula(y ~ x + phylo(1 | species))), Tweedie(); data = data)
        @test_throws r"relmat\(1 \| id\) with predictor-dependent SD requires `K" drm(
            bf(@formula(y ~ x + relmat(1 | id))), Tweedie(); data = data)
        for (lab, f) in (
                "animal" => bf(@formula(y ~ x + animal(1 | id))),
                "spatial" => bf(@formula(y ~ x + spatial(1 | site))))
            @test_throws r"animal and spatial terms are not implemented" drm(
                f, Tweedie(); data = data)
        end

        # unsupported multiple / non-intercept random-effect shapes. Independent intercepts and
        # slopes `(1 | g) + (0 + x | h)` now fit (see test_nongauss_indep_routes.jl); a correlated
        # block beside another term is still refused.
        @test_throws r"a correlated `\(1 \+ x \| g\)` must be the only random-effect term" drm(
            bf(@formula(y ~ x + (1 | g) + (1 + x | h))), Tweedie(); data = data)
        @test_throws r"require a constant `sigma` formula" drm(
            bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ x)), Tweedie(); data = data)
        @test_throws r"require a constant `nu` formula" drm(
            bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(nu ~ x)), Tweedie(); data = data)
        @test_throws r"correlated random slopes `\(1 \+ x \| g\)` are not implemented" drm(
            bf(@formula(y ~ x + (1 + x | g))), Tweedie(); data = data)
    end

    @testset "accessor contract (fixed-effect fit)" begin
        Random.seed!(20261019)
        n = 800; x = randn(n)
        μ = exp.(0.5 .+ 0.3 .* x)
        y = [_rtweedie_contract(μ[i], 2.0, 1.5) for i in 1:n]
        data = (; y, x)
        obs_zero = count(==(0.0), y) / n
        @test 0.1 < obs_zero < 0.6

        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1)), Tweedie(); data = data)
        k = length(coef(fit))
        @test k == 4
        @test is_converged(fit)

        V = vcov(fit)
        @test size(V) == (k, k)
        @test V ≈ V' rtol = 1e-10
        @test all(diag(V) .> 0)
        @test stderror(fit) ≈ sqrt.(diag(V))

        ci = confint(fit)
        @test length(ci) == k
        @test all(c.lower < c.estimate < c.upper for c in ci)
        @test [c.estimate for c in ci] ≈ coef(fit)

        ct = coeftable(fit)
        @test size(ct.cols[1], 1) == k
        @test length(ct.rownms) == k

        ŷ = fitted(fit)
        @test length(ŷ) == n
        @test all(ŷ .> 0)
        @test mean(ŷ) ≈ mean(y) rtol = 0.05

        @test predict(fit, data) ≈ ŷ

        pp = predict_parameters(fit, data)
        @test pp[:mu] ≈ ŷ                      # response scale, not log scale
        @test all(1 .< pp[:nu] .< 2)
        @test all(pp[:sigma] .> 0)

        s = simulate(fit; rng = MersenneTwister(5))
        @test length(s) == n
        @test all(s .>= 0)
        @test abs(count(==(0.0), s) / n - obs_zero) < 0.05

        r = residuals(fit)
        @test length(r) == n && all(isfinite, r)
        # no closed-form Tweedie CDF: quantile residuals are refused (see
        # test_quantile_residuals.jl)
        @test_throws ArgumentError residuals(fit; type = :quantile)

        @test aic(fit) ≈ -2 * loglik(fit) + 2 * dof(fit)
        @test dof(fit) == k
        @test isfinite(deviance(fit))
        @test isfinite(dof_residual(fit)) && dof_residual(fit) == n - k
    end

    # is_converged is true only when convergence_status is :converged (FX3b).
    # Rule 1 does not apply: the optimiser flag stays true, and both
    # log-likelihoods are strictly above -1e15. Rule 2 does not apply:
    # geometry is :ok, every coefficient is finite, and the design-rank
    # flag is recorded only on the Gaussian route (src/gaussian_core.jl),
    # so a Tweedie fit is not caught there. _nondegenerate_fit then returns
    # true because the family is not Gaussian. Both fits warn that the
    # Hessian is numerically singular. The pseudo-inverse has a smallest
    # eigenvalue of 0. Rule 3 requires that eigenvalue to be strictly
    # positive, so convergence_status returns :degenerate at rule 3.
    @testset "degenerate responses (current behaviour)" begin
        n = 200; x = randn(MersenneTwister(3), n)
        f = bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1))

        fit0 = @test_logs (:warn, r"numerically singular") (:warn, r"ended at a clamp") match_mode = :any drm(
            f, Tweedie(); data = (; y = zeros(n), x))
        @test !is_converged(fit0)
        @test fit0.converged
        @test fit0.geometry === :ok
        @test all(isfinite, fit0.theta)
        @test coef(fit0, :mu)[1] < -20          # log mean driven to -inf
        @test loglik(fit0) ≈ 0 atol = 1e-6
        @test bridge_diagnostics(fit0).boundary == 1:4   # every coordinate flagged
        @test all(isnan, fit0.vcov)             # not a positive definite covariance

        y1 = vcat(1.3, zeros(n - 1))
        fit1 = @test_logs (:warn, r"numerically singular") (:warn, r"ended at a clamp") match_mode = :any drm(
            f, Tweedie(); data = (; y = y1, x))
        @test !is_converged(fit1)
        @test fit1.converged
        @test fit1.geometry === :ok
        @test all(isfinite, fit1.theta)
        @test coef(fit1, :nu)[1] < -11.9  # power pinned at its lower clamp
        @test loglik(fit1) > -1e15
        @test bridge_diagnostics(fit1).boundary == [4]
        @test all(isnan, fit1.vcov[4, :]) && all(isnan, fit1.vcov[:, 4])
        @test all(isfinite, fit1.vcov[1:3, 1:3])
        @test issymmetric(fit1.vcov[1:3, 1:3])
    end
end
