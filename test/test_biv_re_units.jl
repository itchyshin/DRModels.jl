# Bivariate Gaussian with an ordinary `(1 | p | g)` pair: the fit must not depend on the units of the
# responses or on a common shift. Second independent check of 23 December 2026.
#
#   1. Units. With y1 * 100 and y2 * 0.01 the fixed starting group SDs (0.5 and 0.2, whatever the units)
#      sent 27 of 30 ML fits to a wrong optimum with group correlation +1 or -1, up to 21.5 log-likelihood
#      units below the right one, with `converged = true`. The fit now works in internal units (each
#      response centred on its seed regression and divided by the root mean square of the seed
#      residuals) and transforms back exactly.
#   2. Shift. The responses were centred only when one sat more than 100 seed-residual SDs from zero,
#      and that SD holds the group variance: repeatable data with a mean of 20 to 90 lost digits and
#      read `:not_converged`. The responses are now always centred.
#   3. A bivariate LogNormal model with `(1 | p | g)` is refused by name, through `drm` and the R bridge.
using DRModels
using Test, LinearAlgebra, Logging, Random

const _BRU_F = bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)),
                  sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
_bru_quiet(f) = with_logger(f, NullLogger())

# 40 groups of 2 to 8 rows, group SDs 0.7 and 0.8, group correlation 0.4 (the checker's generator)
function _bru_sim(seed)
    r = MersenneTwister(seed)
    gi = reduce(vcat, [fill(k, rand(r, 2:8)) for k in 1:40]); n = length(gi)
    u = 0.7 .* randn(r, 40); v = 0.8 .* (0.4 .* u ./ 0.7 .+ sqrt(1 - 0.4^2) .* randn(r, 40))
    x1 = randn(r, n); x2 = randn(r, n); z = randn(r, n)
    return (g = string.("g", gi), x1 = x1, x2 = x2, y1 = 0.3 .* x1 .+ u[gi] .+ z,
            y2 = -0.2 .* x2 .+ v[gi] .+ 0.3 .* z .+ 0.9 .* randn(r, n))
end

# Coefficients and covariance of a fit of (a * y1, b * y2), put back on the units of (y1, y2).
function _bru_back(fit, a, b)
    bl = Dict(fit.blocks)
    D = ones(length(fit.theta)); D[bl[:mu1]] .= a; D[bl[:mu2]] .= b; D[bl[:groupcov][2]] = b
    th = fit.theta ./ D
    th[first(bl[:sigma1])] -= log(a); th[first(bl[:sigma2])] -= log(b)
    th[bl[:groupcov][1]] -= log(a); th[bl[:groupcov][3]] -= log(b)
    return th, Matrix(fit.vcov) ./ (D * D')
end

@testset "bivariate ordinary (1 | p | g): the fit does not depend on the units of the responses" begin
    for seed in 1:4, method in (:ML, :REML)
        d = _bru_sim(seed); n = length(d.g)
        ref = _bru_quiet(() -> drm(_BRU_F, Gaussian(); data = d, method = method))
        @test DRModels.convergence_status(ref) === :converged
        se = sqrt.(diag(ref.vcov))
        Σ0 = ref.ranef.Sigma_g; cor0 = Σ0[1, 2] / sqrt(Σ0[1, 1] * Σ0[2, 2])
        @test abs(cor0) < 0.9                                  # an interior optimum
        for (a, b) in ((100.0, 0.01), (0.01, 100.0), (1000.0, 1000.0), (1e-4, 1e5))
            fit = _bru_quiet(() -> drm(_BRU_F, Gaussian(); data = merge(d, (y1 = a .* d.y1, y2 = b .* d.y2)), method = method))
            # log-likelihood: the Jacobian of the unit change, n rows for ML and n - 2 for REML
            # (two mean coefficients per response are integrated out)
            p = method === :REML ? 2 : 0
            @test fit.loglik + (n - p) * (log(a) + log(b)) ≈ ref.loglik atol = 1e-6
            th, V = _bru_back(fit, a, b)
            @test maximum(abs.(th .- ref.theta) ./ se) <= 1e-5
            @test maximum(abs.(V .- ref.vcov) ./ (se * se')) <= 1e-5
            Σ = fit.ranef.Sigma_g
            @test Σ ≈ Σ0 .* ([a, b] * [a, b]') rtol = 1e-6
            @test Σ[1, 2] / sqrt(Σ[1, 1] * Σ[2, 2]) ≈ cor0 atol = 1e-6
            @test DRModels.ranef(fit)[:g] ≈ DRModels.ranef(ref)[:g] .* [a, b] rtol = 1e-6
            @test fitted(fit)[:mu1] ≈ a .* fitted(ref)[:mu1] rtol = 1e-6 atol = 1e-8 * a
            @test fitted(fit)[:mu2] ≈ b .* fitted(ref)[:mu2] rtol = 1e-6 atol = 1e-8 * b
            @test fit.converged
            @test DRModels.convergence_status(fit) === :converged
            # the stored objective is the negative log-likelihood in the units of the data
            @test (method === :REML ? fit.nll.objective : fit.nll)(fit.theta) ≈ -fit.loglik atol = 1e-8
            @test fit.nll(fit.theta) ≈ -fit.ml_loglik atol = 1e-8
        end
    end
end

# The status is judged in the internal units of the fit. The shared rule
# `max(|g| .* max(1, |theta|)) / max(1, |objective|)` is absolute: with y1 * 1e6 and y2 * 1e-6 the
# status of 22 of 120 ML fits changed, and with y1 * 1e-10 that of 115 of 120, at the same estimates.
@testset "bivariate ordinary (1 | p | g): the status does not depend on the units either" begin
    for seed in 1:4, method in (:ML, :REML)
        d = _bru_sim(seed)
        ref = _bru_quiet(() -> drm(_BRU_F, Gaussian(); data = d, method = method))
        @test DRModels.convergence_status(ref) === :converged
        rg0 = DRModels._relative_objective_gradient(ref)
        for (a, b) in ((1e6, 1e-6), (1e-8, 1e8), (1e-10, 1.0), (1e9, 1e9))
            fit = _bru_quiet(() -> drm(_BRU_F, Gaussian(); data = merge(d, (y1 = a .* d.y1, y2 = b .* d.y2)), method = method))
            @test fit.converged
            @test DRModels.convergence_status(fit) === :converged
            # nor does the printout, which said that the Hessian is not positive definite
            @test !occursin("Wald SEs withheld", sprint(show, MIME"text/plain"(), fit))
            rg = DRModels._relative_objective_gradient(fit)
            @test rg <= 1e-4 && rg <= max(100 * rg0, 1e-7)       # the same size, not only below the limit
        end
        # a shift of both responses does not change it
        fs = _bru_quiet(() -> drm(_BRU_F, Gaussian(); data = merge(d, (y1 = d.y1 .+ 1e4, y2 = d.y2 .- 1e4)), method = method))
        @test DRModels.convergence_status(fs) === :converged
        @test DRModels._relative_objective_gradient(fs) <= max(100 * rg0, 1e-7)
    end
end

# G groups of m rows, group SDs 1 and about 0.94, residual SD s, both responses around `mean`
function _bru_mid(seed, G, m, s, mean)
    r = MersenneTwister(seed); gi = repeat(1:G, inner = m); n = G * m
    u = randn(r, G); v = 0.5 .* u .+ 0.8 .* randn(r, G); x1 = randn(r, n); x2 = randn(r, n)
    return (g = string.("g", gi), x1 = x1, x2 = x2, y1 = mean .+ 0.3 .* x1 .+ u[gi] .+ s .* randn(r, n),
            y2 = mean .- 0.2 .* x2 .+ v[gi] .+ s .* randn(r, n))
end

@testset "bivariate ordinary (1 | p | g): repeatable data with a mean far from zero" begin
    # the three cells read `:not_converged` (ML) before the responses were always centred
    for (seed, G, m, s, mean) in ((2, 100, 10, 0.1, 50.0), (1, 100, 2, 0.05, 50.0), (1, 100, 10, 0.05, 20.0)),
        method in (:ML, :REML)
        d = _bru_mid(seed, G, m, s, mean)
        fit = _bru_quiet(() -> drm(_BRU_F, Gaussian(); data = d, method = method))
        @test fit.converged
        @test DRModels.convergence_status(fit) === :converged
        # the same data with the mean taken off, and with 2000 added: the same fit
        for shift in (-mean, 2000.0)
            ds = merge(d, (y1 = d.y1 .+ shift, y2 = d.y2 .+ shift))
            fs = _bru_quiet(() -> drm(_BRU_F, Gaussian(); data = ds, method = method))
            @test fs.loglik ≈ fit.loglik atol = 1e-6
            @test DRModels.convergence_status(fs) === :converged
            dθ = fs.theta .- fit.theta
            icpt = [first(Dict(fit.blocks)[:mu1]), first(Dict(fit.blocks)[:mu2])]
            @test dθ[icpt] ≈ [shift, shift] rtol = 1e-7
            dθ[icpt] .= 0
            @test maximum(abs.(dθ) ./ sqrt.(diag(fit.vcov))) <= 1e-4
            @test sqrt.(diag(fs.vcov)) ≈ sqrt.(diag(fit.vcov)) rtol = 1e-4
        end
    end
end

@testset "bivariate LogNormal with (1 | p | g) is refused by name" begin
    r = MersenneTwister(1); g = repeat(1:20, inner = 4)
    d = (g = string.(g), x = randn(r, 80), y1 = exp.(randn(r, 80)), y2 = exp.(randn(r, 80)))
    F = bf(mu1 = @formula(y1 ~ x + (1 | p | g)), mu2 = @formula(y2 ~ x + (1 | p | g)),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    for method in (:ML, :REML)
        err = try drm(F, LogNormal(); data = d, method = method); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("(1 | p | g)", err.msg) && occursin("LogNormal", err.msg)
    end
    form = Dict("mu1" => "y1 ~ x + (1 | p | g)", "mu2" => "y2 ~ x + (1 | p | g)",
                "sigma1" => "sigma1 ~ 1", "sigma2" => "sigma2 ~ 1", "rho12" => "rho12 ~ 1")
    dd = Dict{String,Any}(String(k) => v for (k, v) in pairs(d))
    for call in (DRModels.drm_bridge, DRModels.drm_bridge_inference)
        err = try call(; formula = form, family = "biv_lognormal", data = dd); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("(1 | p | g)", err.msg) && occursin("LogNormal", err.msg)
    end
    # the same model without the random effect still fits, and so does the Gaussian pair on the logs
    F0 = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ 1),
            sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    @test _bru_quiet(() -> drm(F0, LogNormal(); data = d)) isa DRModels.DrmFit
    @test _bru_quiet(() -> drm(F, Gaussian(); data = merge(d, (y1 = log.(d.y1), y2 = log.(d.y2))))) isa DRModels.DrmFit
end
