# Issue #2021: Bivariate Student-t curvature at the Gaussian limit.
#
# Near the Gaussian limit (`1 / nu < 1e-3` in every row), the residual bivariate
# Student-t log-likelihood flattens along `nu`. Local curvature and Hessian
# diagnostics (`hessian(fit)`, `pd_hessian`, `max_gradient`) depend on the
# evaluated degrees of freedom and nuisance coordinates (including the guarded
# `rho12` link coordinate), and stay distinct from the `:gaussian_limit`
# boundary classification in `convergence_info(fit)`.
using DRModels
using Test, LinearAlgebra, Logging
import Distributions, ForwardDiff

function _biv_t_gl2021_ranks(v::AbstractVector{<:Real})
    p = sortperm(v)
    r = Vector{Float64}(undef, length(v))
    @inbounds for (k, idx) in enumerate(p)
        r[idx] = Float64(k)
    end
    return r
end

function _biv_t_gl2021_fixture()
    idx = collect(1:96)
    x = sin.(0.13 .* idx)
    s = sin.(1.2 .* idx)
    c = cos.(0.7 .* idx)
    q = a -> Distributions.quantile.(Distributions.Normal(),
                                     (_biv_t_gl2021_ranks(a) .- 0.5) ./ length(a))
    u = q(s)
    v = q(c)
    return ((; x,
             y1 = 0.35 .+ 0.4 .* x .+ 0.3 .* u,
             y2 = 0.15 .- 0.2 .* x .+ 0.2 .* v .+ 0.11 .* u),
            length(unique(s)) == length(s) && length(unique(c)) == length(c))
end

function _biv_t_gl2021_theta(fit_g::DrmFit, eta_nu::Float64;
                             ls_shift::Float64 = 0.0, rho_shift::Float64 = 0.0)
    return vcat(
        coef(fit_g, :mu1),
        coef(fit_g, :mu2),
        coef(fit_g, :sigma1) .+ ls_shift,
        coef(fit_g, :sigma2) .+ ls_shift,
        [eta_nu],
        coef(fit_g, :rho12) .+ rho_shift,
    )
end

function _biv_t_gl2021_curvature(nll, theta::Vector{Float64})
    Hraw = Matrix{Float64}(ForwardDiff.hessian(nll, theta))
    H = Symmetric(0.5 .* (Hraw .+ Hraw'))
    F = cholesky(H; check = false)
    ev = eigvals(H)
    rcond = ev[end] > 0 ? ev[1] / ev[end] : NaN
    return (; H, F, pd = isposdef(F), ev, rcond)
end

@testset "bivariate Student-t curvature at the Gaussian limit (#2021)" begin
    data, no_ties = _biv_t_gl2021_fixture()
    @test no_ties

    f = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x))
    fit_g = drm(f, Gaussian(); data = data)
    @test is_converged(fit_g)

    fit = with_logger(NullLogger()) do
        drm(f, Student(); data = data)
    end
    @test first.(fit.blocks) == [:mu1, :mu2, :sigma1, :sigma2, :nu, :rho12]
    nu_idx = only(last(fit.blocks[5]))
    @test nu_idx == 7

    @testset "ordinary fit hits :gaussian_limit boundary near the Gaussian log-likelihood" begin
        info = convergence_info(fit)
        @test isfinite(loglik(fit))
        @test isapprox(loglik(fit), loglik(fit_g); atol = 1e-6)
        @test all(v -> 1 / v < DRModels._STUDENT_NU_BOUNDARY_INV, fit.scales[:nu])
        @test info.convergence_status === :boundary
        @test !info.converged
        @test !is_converged(fit)
        @test (name = "nu", kind = :gaussian_limit) in info.boundary_params
        @test info.pd_hessian === false

        H_fit = hessian(fit)
        @test size(H_fit) == (length(coef(fit)), length(coef(fit)))
        @test all(isfinite, H_fit)

        # Correlation link coordinate uses DRModels.RHO_GUARD.
        @test isapprox(DRModels.RHO_GUARD * tanh(coef(fit, :rho12)[1]),
                       fit.scales[:rho12][1]; atol = 1e-12)
        @test isapprox(atanh(fit_g.scales[:rho12][1] / DRModels.RHO_GUARD),
                       coef(fit_g, :rho12)[1]; atol = 1e-12)
    end

    @testset "Hessian curvature depends on evaluated nu while :gaussian_limit stays unchanged" begin
        nu_low = 1.0e4
        nu_mid = 1.0e8
        eta_huge = 45.0

        theta_low = _biv_t_gl2021_theta(fit_g, log(nu_low - 2.0))
        theta_mid = _biv_t_gl2021_theta(fit_g, log(nu_mid - 2.0))
        theta_huge = _biv_t_gl2021_theta(fit_g, eta_huge)

        curv_low = _biv_t_gl2021_curvature(fit.nll, theta_low)
        curv_mid = _biv_t_gl2021_curvature(fit.nll, theta_mid)
        curv_huge = _biv_t_gl2021_curvature(fit.nll, theta_huge)

        @test curv_low.pd
        @test curv_mid.pd
        @test 0 < curv_mid.H[nu_idx, nu_idx] < curv_low.H[nu_idx, nu_idx]
        @test isapprox(curv_low.H[nu_idx, nu_idx] / curv_mid.H[nu_idx, nu_idx],
                       nu_mid / nu_low; rtol = 0.05)
        @test 0 < curv_mid.rcond < curv_low.rcond / 1000

        # Far along the flat ridge, the likelihood matches the Gaussian limit
        # while the nu curvature vanishes and the Hessian is no longer PD.
        @test isapprox(-fit.nll(theta_huge), loglik(fit_g); atol = 1e-10)
        @test abs(curv_huge.H[nu_idx, nu_idx]) <= 1e-12
        @test !curv_huge.pd

        # A fit evaluated at finite nu = 1e8 with its positive-definite Hessian
        # still reports `:boundary` with `:gaussian_limit`, distinguishing the
        # boundary classification from `pd_hessian`.
        V_mid = Matrix(inv(curv_mid.F))
        scales_mid = Dict{Symbol,Vector{Float64}}(
            :sigma1 => fill(exp(theta_mid[5]), fit.nobs),
            :sigma2 => fill(exp(theta_mid[6]), fit.nobs),
            :nu => fill(2.0 + exp(theta_mid[7]), fit.nobs),
            :rho12 => fill(DRModels.RHO_GUARD * tanh(theta_mid[8]), fit.nobs),
            :eta_rho12 => fill(theta_mid[8], fit.nobs),
        )
        fit_mid = DRModels._withformula(
            DRModels._withnll(
                DrmFit(fit.family, fit.blocks, fit.coefnames, theta_mid, V_mid,
                       -fit.nll(theta_mid), fit.nobs, true, fit_g.means, fit.obs, scales_mid),
                fit.nll),
            fit.formula)
        info_mid = convergence_info(fit_mid)
        @test isapprox(loglik(fit_mid), loglik(fit); atol = 1e-6)
        @test info_mid.pd_hessian === true
        @test isfinite(info_mid.max_gradient) && info_mid.max_gradient <= 1e-3
        @test info_mid.convergence_status === :boundary
        @test !info_mid.converged
        @test (name = "nu", kind = :gaussian_limit) in info_mid.boundary_params
    end

    @testset "curvature at fixed finite nu also depends on nuisance coordinates" begin
        eta_fixed = log(1.0e4 - 2.0)
        curv_base = _biv_t_gl2021_curvature(fit.nll, _biv_t_gl2021_theta(fit_g, eta_fixed))
        curv_scale = _biv_t_gl2021_curvature(fit.nll,
            _biv_t_gl2021_theta(fit_g, eta_fixed; ls_shift = -0.5))
        curv_rho = _biv_t_gl2021_curvature(fit.nll,
            _biv_t_gl2021_theta(fit_g, eta_fixed; rho_shift = 0.5))

        @test curv_base.pd && curv_base.H[nu_idx, nu_idx] > 0
        @test curv_scale.H[nu_idx, nu_idx] < 0
        @test !curv_scale.pd
        @test abs(curv_rho.H[nu_idx, nu_idx] - curv_base.H[nu_idx, nu_idx]) > 1e-4
    end
end
