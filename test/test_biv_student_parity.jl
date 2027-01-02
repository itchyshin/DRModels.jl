# Parity, exact-density, Hessian-SE, scale-equivariance, and boundary-honesty
# tests for bivariate Student-t (`src/bivariate_student.jl`).

using DRModels
using Test, Random, LinearAlgebra, Logging
using Distributions: Chisq
using ForwardDiff
using SpecialFunctions: loggamma

function _biv_t_logpdf_big(y1, y2, μ1, μ2, ls1, ls2, ρ, ν)
    setprecision(BigFloat, 256) do
        z1 = (BigFloat(y1) - BigFloat(μ1)) * exp(-BigFloat(ls1))
        z2 = (BigFloat(y2) - BigFloat(μ2)) * exp(-BigFloat(ls2))
        rb = BigFloat(ρ)
        nub = BigFloat(ν)
        om = 1 - rb^2
        d2 = (z1^2 - 2 * rb * z1 * z2 + z2^2) / om
        ll = (loggamma((nub + 2) / 2) - loggamma(nub / 2)) - log(nub) - log(BigFloat(pi)) -
             BigFloat(ls1) - BigFloat(ls2) - 0.5 * log(om) - ((nub + 2) / 2) * log1p(d2 / nub)
        Float64(ll)
    end
end

function _central_fd_hessian(f, x; h = 1e-3)
    p = length(x)
    H = zeros(p, p)
    for i in 1:p
        ei = zeros(p); ei[i] = h
        H[i, i] = (f(x + ei) - 2 * f(x) + f(x - ei)) / h^2
        for j in (i + 1):p
            ej = zeros(p); ej[j] = h
            val = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h^2)
            H[i, j] = val
            H[j, i] = val
        end
    end
    return H
end

function _sim_biv_student(seed; n = 400, nu = 5.0, rho = 0.5, s1 = 0.8, s2 = 1.2)
    rng = MersenneTwister(seed)
    x = randn(rng, n)
    z = randn(rng, n)
    e1 = randn(rng, n)
    e2 = rho .* e1 .+ sqrt(1 - rho^2) .* randn(rng, n)
    if isfinite(nu)
        sh = [sqrt(nu / rand(rng, Chisq(nu))) for _ in 1:n]
        e1 .*= sh
        e2 .*= sh
    end
    y1 = 0.5 .+ 0.7 .* x .+ s1 .* e1
    y2 = -0.3 .+ 0.4 .* x .+ s2 .* e2
    w = 0.5 .+ 1.5 .* rand(rng, n)
    return (; y1, y2, x, z, w)
end

const _F_BIV_STD = bf(
    mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
    sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
    nu = @formula(nu ~ 1), rho12 = @formula(rho12 ~ 1),
)

@testset "bivariate Student-t parity, SEs, scaling, and boundary honesty" begin

    @testset "exact density and overflow-free large-eta_nu kernel" begin
        d = _sim_biv_student(401; n = 20, nu = 5.0)
        fit = drm(_F_BIV_STD, Student(); data = d)
        θ = copy(fit.theta)
        b1, b2 = θ[1:2], θ[3:4]
        ls1, ls2 = θ[5], θ[6]
        ρ = DRModels.RHO_GUARD * tanh(θ[8])
        μ1 = b1[1] .+ b1[2] .* d.x
        μ2 = b2[1] .+ b2[2] .* d.x

        # Exact BigFloat agreement across interior and large nu
        for nu_val in (2.5, 5.0, 10.0, 1e3, 1e6, 1e14)
            θ[7] = log(nu_val - 2.0)
            ref_nll = -sum(_biv_t_logpdf_big(d.y1[i], d.y2[i], μ1[i], μ2[i], ls1, ls2, ρ, nu_val)
                           for i in eachindex(d.y1))
            @test isfinite(fit.nll(θ))
            @test fit.nll(θ) ≈ ref_nll atol = 1e-8
        end

        # Overflow-free Gaussian limit: eta_nu = 800 (exp(800) == Inf) must stay finite
        # and equal the exact bivariate Gaussian NLL with finite AD gradient.
        θ[7] = 800.0
        om = 1 - ρ^2
        gauss_nll = sum(
            begin
                z1 = (d.y1[i] - μ1[i]) * exp(-ls1)
                z2 = (d.y2[i] - μ2[i]) * exp(-ls2)
                d2 = (z1^2 - 2 * ρ * z1 * z2 + z2^2) / om
                log(2π) + ls1 + ls2 + 0.5 * log(om) + 0.5 * d2
            end for i in eachindex(d.y1)
        )
        @test isfinite(fit.nll(θ))
        @test fit.nll(θ) ≈ gauss_nll atol = 1e-10
        g800 = ForwardDiff.gradient(fit.nll, θ)
        @test all(isfinite, g800)
        @test g800[7] == 0.0
    end

    @testset "interior heavy-tailed fits (nu in {3, 5, 10}): convergence and central-FD SEs" begin
        for nu_true in (3.0, 5.0, 10.0)
            d = _sim_biv_student(500 + Int(nu_true); n = 400, nu = nu_true)
            fit = drm(_F_BIV_STD, Student(); data = d)
            @test fit.converged
            @test is_converged(fit)
            @test convergence_status(fit) === :converged
            g = ForwardDiff.gradient(fit.nll, fit.theta)
            @test maximum(abs, g) < 1e-6
            H_ad = ForwardDiff.hessian(fit.nll, fit.theta)
            @test minimum(eigvals(Symmetric(H_ad))) > 0
            H_fd = _central_fd_hessian(fit.nll, fit.theta; h = 1e-3)
            se_fd = sqrt.(diag(inv(Symmetric(H_fd))))
            @test maximum(abs.(stderror(fit) .- se_fd) ./ se_fd) < 1e-4
        end
    end

    @testset "covariates in sigma1, sigma2, nu, rho12 + prior weights" begin
        rng = MersenneTwister(2026)
        n = 500
        x = randn(rng, n); z = randn(rng, n)
        s1 = exp.(-0.2 .+ 0.3 .* z)
        s2 = exp.(0.1 .- 0.25 .* z)
        nu_v = 2 .+ exp.(1.0 .+ 0.5 .* z)
        rho_v = tanh.(0.4 .+ 0.35 .* x)
        e1 = randn(rng, n)
        e2 = rho_v .* e1 .+ sqrt.(1 .- rho_v .^ 2) .* randn(rng, n)
        sh = [sqrt(nu_v[i] / rand(rng, Chisq(nu_v[i]))) for i in 1:n]
        y1 = 0.5 .+ 0.6 .* x .+ s1 .* e1 .* sh
        y2 = -0.3 .+ 0.4 .* x .+ s2 .* e2 .* sh
        w = 0.5 .+ 1.5 .* rand(rng, n)
        d = (; y1, y2, x, z, w)
        f_cov = bf(
            mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
            sigma1 = @formula(sigma1 ~ z), sigma2 = @formula(sigma2 ~ z),
            nu = @formula(nu ~ z), rho12 = @formula(rho12 ~ x),
        )
        for (label, fit) in (
            ("unweighted", drm(f_cov, Student(); data = d)),
            ("weighted", drm(f_cov, Student(); data = d, weights = d.w)),
        )
            @test is_converged(fit)
            @test convergence_status(fit) === :converged
            H_fd = _central_fd_hessian(fit.nll, fit.theta; h = 1e-3)
            se_fd = sqrt.(diag(inv(Symmetric(H_fd))))
            @test maximum(abs.(stderror(fit) .- se_fd) ./ se_fd) < 1e-4
        end
    end

    @testset "affine response-scale equivariance (y * 1e4 + 1e5 and y * 1e-4)" begin
        d = _sim_biv_student(105; n = 400, nu = 5.0)
        base = drm(_F_BIV_STD, Student(); data = d)
        @test is_converged(base)

        for (k, shift1, shift2) in ((1e4, 1e5, -1e5), (1e-4, -0.5, 0.25))
            ds = (; y1 = d.y1 .* k .+ shift1, y2 = d.y2 .* k .+ shift2, x = d.x)
            fs = drm(_F_BIV_STD, Student(); data = ds)
            @test fs.converged
            @test is_converged(fs)
            @test convergence_status(fs) === :converged
            @test loglik(fs) ≈ loglik(base) - 2 * length(d.y1) * log(k) atol = 1e-6

            expected_coef = copy(coef(base))
            expected_coef[1] = k * expected_coef[1] + shift1
            expected_coef[2] = k * expected_coef[2]
            expected_coef[3] = k * expected_coef[3] + shift2
            expected_coef[4] = k * expected_coef[4]
            expected_coef[5] += log(k)
            expected_coef[6] += log(k)
            @test coef(fs) ≈ expected_coef rtol = 1e-5 atol = 1e-6

            expected_se = copy(stderror(base))
            expected_se[1:4] .*= k
            @test stderror(fs) ≈ expected_se rtol = 1e-4
        end
    end

    @testset "no-intercept submodels and DRMControl(se = false)" begin
        d = _sim_biv_student(105; n = 400, nu = 5.0)
        f_nonu_int = bf(
            mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
            sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
            nu = @formula(nu ~ 0 + x), rho12 = @formula(rho12 ~ 1),
        )
        fit_nonu = drm(f_nonu_int, Student(); data = d)
        @test is_converged(fit_nonu)

        f_nosig_int = bf(
            mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
            sigma1 = @formula(sigma1 ~ 0 + x), sigma2 = @formula(sigma2 ~ 1),
            nu = @formula(nu ~ 1), rho12 = @formula(rho12 ~ 1),
        )
        fit_nosig = drm(f_nosig_int, Student(); data = d)
        @test is_converged(fit_nosig)

        fit_nose = drm(_F_BIV_STD, Student(); data = d, control = DRMControl(se = false))
        @test is_converged(fit_nose)
        @test convergence_status(fit_nose) === :converged
        @test !any(isfinite, stderror(fit_nose))
    end

    @testset "honest flat-likelihood boundary flagging at Gaussian limit + finite simulate" begin
        # Gaussian bivariate data: nu runs to the flat Gaussian-limit ridge.
        # Must match bivariate Gaussian loglik, flag :boundary / !is_converged,
        # emit the Student boundary warning, and simulate finite draws even at nu = Inf.
        d_gauss = _sim_biv_student(7; n = 300, nu = Inf, rho = 0.4)
        f_g = bf(
            mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
            sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
            rho12 = @formula(rho12 ~ 1),
        )
        fit_g = drm(f_g, Gaussian(); data = d_gauss)
        fit_t = with_logger(NullLogger()) do
            drm(_F_BIV_STD, Student(); data = d_gauss)
        end
        @test fit_t.scales[:nu][1] > 1000
        @test loglik(fit_t) ≈ loglik(fit_g) atol = 1e-6
        @test !is_converged(fit_t)
        @test convergence_status(fit_t) === :boundary

        # Confirm the Student Gaussian-limit warning fires when not silenced.
        @test_logs (:warn, r"Gaussian limit") match_mode = :any begin
            drm(_F_BIV_STD, Student(); data = d_gauss)
        end

        # DRMControl(se = false) still honestly flags :boundary at the Gaussian limit.
        fit_t_nose = with_logger(NullLogger()) do
            drm(_F_BIV_STD, Student(); data = d_gauss, control = DRMControl(se = false))
        end
        @test !is_converged(fit_t_nose)
        @test convergence_status(fit_t_nose) === :boundary

        # `_simulate_once` stays finite even if nu is literally Inf.
        nu_saved = copy(fit_t.scales[:nu])
        try
            fit_t.scales[:nu] .= Inf
            sim = DRModels._simulate_once(fit_t, MersenneTwister(1))
            @test all(isfinite, sim[:mu1])
            @test all(isfinite, sim[:mu2])
        finally
            fit_t.scales[:nu] .= nu_saved
        end
    end

end

# `0 + factor` is the same model as an intercept plus the factor, so it must be standardized
# the same way (the constant is in the column span of both designs).
@testset "bivariate Student: 0 + factor designs at large response scale" begin
    rng = Xoshiro(2143)
    n = 120; s = 1e5
    x = randn(rng, n); g = [iseven(i) ? "a" : "b" for i in 1:n]
    u = [sqrt(8 / sum(abs2, randn(rng, 8))) for _ in 1:n]
    z1 = randn(rng, n); z2 = 0.5 .* z1 .+ sqrt(0.75) .* randn(rng, n)
    d = (; y1 = s .* (2 .+ 0.5 .* x .+ ifelse.(g .== "a", 1.0, 3.0) .* z1 .* u),
         y2 = s .* (1 .- 0.3 .* x .+ z2 .* u), x, g)
    coded(m1, s1) = drm(bf(mu1 = m1, mu2 = @formula(y2 ~ x), sigma1 = s1,
        sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1)), Student(); data = d)
    ref = coded(@formula(y1 ~ g + x), @formula(sigma1 ~ g))
    cell = coded(@formula(y1 ~ 0 + g + x), @formula(sigma1 ~ 0 + g))
    @test convergence_status(cell) === convergence_status(ref)
    @test convergence_status(cell) === :converged
    @test loglikelihood(cell) ≈ loglikelihood(ref) atol = 1e-6
    @test all(isfinite, cell.vcov)
end

# A zero-weight row is not in the likelihood, so it must not set the standardization units.
@testset "bivariate Student: zero-weight rows do not set the response units" begin
    rng = Xoshiro(21430)
    n = 120
    x = randn(rng, n)
    u = [sqrt(8 / sum(abs2, randn(rng, 8))) for _ in 1:n]
    z1 = randn(rng, n); z2 = 0.5 .* z1 .+ sqrt(0.75) .* randn(rng, n)
    y1 = 2 .+ 0.5 .* x .+ z1 .* u; y2 = 1 .- 0.3 .* x .+ z2 .* u
    w = ones(n); w[1:3] .= 0; y1[1:3] .= 1e30
    form = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1),
        sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    kept = drm(form, Student(); data = (; y1 = y1[4:n], y2 = y2[4:n], x = x[4:n]))
    weighted = drm(form, Student(); data = (; y1, y2, x), weights = w)
    @test loglikelihood(weighted) ≈ loglikelihood(kept) atol = 1e-6
    @test coef(weighted) ≈ coef(kept) atol = 1e-6
end
