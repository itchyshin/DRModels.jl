# #969 / #937: a Student fit whose degrees of freedom have run to the Gaussian limit
# (1/nu < 1e-3) is not an interior optimum. Before this change the univariate and the
# bivariate (`biv_student`) routes both reported `:converged` for some such fits, with a
# nu standard error of ~1e-18 and a zero-width interval, because the pseudo-inverse of
# the singular Hessian hands back a variance of ~0 for the flat nu coordinate.
#
# The tests check the RULE, not one seed's path: the same seed draws different data on
# Julia 1.10 and 1.12, so no fit below is required to land on a particular value.
using DRModels
using Test, Random, Logging

# Bivariate t data (shared mixing variable) or, with nu = Inf, bivariate Gaussian data.
function _bivdata_gl(seed; n = 300, nu = Inf, rho = 0.5)
    rng = MersenneTwister(seed)
    x = randn(rng, n)
    e1 = randn(rng, n); e2 = rho .* e1 .+ sqrt(1 - rho^2) .* randn(rng, n)
    if isfinite(nu)
        k = Int(nu)
        w = [sqrt(nu / sum(abs2, randn(rng, k))) for _ in 1:n]   # nu / chisq_nu
        e1 .*= w; e2 .*= w
    end
    return (; y1 = 0.5 .+ 0.6 .* x .+ 0.8 .* e1, y2 = -0.3 .+ 0.4 .* x .+ 0.67 .* e2, x)
end
const _FM_BIV_GL = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
                      sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
                      nu = @formula(nu ~ 1), rho12 = @formula(rho12 ~ 1))
const _FM_UNI_GL = bf(@formula(y ~ 1 + x), @formula(sigma ~ 1), @formula(nu ~ 1))
_quiet_gl(f) = with_logger(f, NullLogger())
_numax_gl(fit) = maximum(fit.scales[:nu])

@testset "Student nu at the Gaussian limit is :boundary, never :converged (#969, #937)" begin
    @testset "the rule, on a fit with a known interior optimum (bivariate)" begin
        fit = _quiet_gl(() -> drm(_FM_BIV_GL, Student(); data = _bivdata_gl(11; nu = 4)))
        @test _numax_gl(fit) < 100                      # interior: nu near 4
        @test convergence_status(fit) === :converged
        @test is_converged(fit)
        # Move the stored fitted nu across the cutoff; nothing else about the fit changes.
        # `scales` is a mutable Dict, restored afterwards.
        nu0 = copy(fit.scales[:nu])
        try
            fit.scales[:nu] .= 999.0                    # 1/nu = 1.001e-3: still interior
            @test convergence_status(fit) === :converged
            fit.scales[:nu] .= 1001.0                   # 1/nu = 9.99e-4: the limit
            @test convergence_status(fit) === :boundary
            @test !is_converged(fit)
            fit.scales[:nu] .= nu0
            fit.scales[:nu][1] = 1.0e6                  # one extreme row only (nu ~ x): identified
            @test convergence_status(fit) === :converged
        finally
            fit.scales[:nu] .= nu0
        end
        @test convergence_status(fit) === :converged
    end

    @testset "the rule, on a fit with a known interior optimum (univariate)" begin
        rng = MersenneTwister(12); n = 300; x = randn(rng, n)
        y = 1 .+ 0.5 .* x .+ 0.8 .* [randn(rng) * sqrt(4 / sum(abs2, randn(rng, 4))) for _ in 1:n]
        fit = _quiet_gl(() -> drm(_FM_UNI_GL, Student(); data = (; y, x)))
        @test _numax_gl(fit) < 100
        @test convergence_status(fit) === :converged
        nu0 = copy(fit.scales[:nu])
        try
            fit.scales[:nu] .= 1.0e6
            @test convergence_status(fit) === :boundary
            @test !is_converged(fit)
        finally
            fit.scales[:nu] .= nu0
        end
    end

    @testset "Gaussian data, bivariate: every fit at the limit is non-converged" begin
        nlimit = 0
        for s in 1:24
            fit = _quiet_gl(() -> drm(_FM_BIV_GL, Student(); data = _bivdata_gl(s)))
            if _numax_gl(fit) > 1000
                nlimit += 1
                @test convergence_status(fit) !== :converged
                @test !is_converged(fit)
            end
        end
        @test nlimit >= 3          # Gaussian data reach the limit in most fits (about 60% measured)
    end

    @testset "Gaussian data, univariate: every fit at the limit is non-converged" begin
        nlimit = 0
        for s in 1:24
            rng = MersenneTwister(s); x = randn(rng, 300)
            y = 1 .+ 0.5 .* x .+ exp(-0.4) .* randn(rng, 300)
            fit = _quiet_gl(() -> drm(_FM_UNI_GL, Student(); data = (; y, x)))
            if _numax_gl(fit) > 1000
                nlimit += 1
                @test convergence_status(fit) !== :converged
                @test !is_converged(fit)
            end
        end
        @test nlimit >= 3
    end

    @testset "heavy-tailed data (true nu = 4, bivariate) stay converged" begin
        for s in 1:8
            fit = _quiet_gl(() -> drm(_FM_BIV_GL, Student(); data = _bivdata_gl(s; nu = 4)))
            @test _numax_gl(fit) < 1000
            @test is_converged(fit)
        end
    end
end
