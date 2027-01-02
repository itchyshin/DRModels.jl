# DRModels.jl#2019: the residual bivariate Gaussian ML route can use drmTMB's limit on
# rho12 (`rho12_guard = 0.999999`) and can stop after a given number of iterations
# (`iterations = 1`). Both are opt-in; a call without them is the fit it was before.
# R reference: drmTMB 99bb72f65, logLik 655.321499 with a rho12 boundary (issue #2019).
using DRModels
using Test, Logging, Random

const _I2019 = let i = 1:96
    x = sin.(0.35 .* i); z = cos.(0.11 .* i)
    u = 0.35 .* cos.(0.7 .* i) .+ 0.23 .* sin.(0.91 .* i)
    y1 = 0.4 .+ 0.75 .* x .+ exp.(0.3 .* z) .* u
    near = -0.3 .- 0.2 .* x .+ exp.(-0.23 .* z) .* (u .+ 1e-5 .* sin.(1.2 .* i))
    cap = -0.3 .- 0.2 .* x .+ exp.(-0.23 .* z) .* (0.1 .* cos.(0.7 .* i) .+ 0.31 .* sin.(0.49 .* i))
    (near = (; y1, y2 = near, x, z), cap = (; y1, y2 = cap, x, z, g = repeat(1:12, inner = 8)))
end
const _F2019 = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), sigma1 = @formula(sigma1 ~ z),
                  sigma2 = @formula(sigma2 ~ z), rho12 = @formula(rho12 ~ 1))
_quiet2019(f) = with_logger(f, NullLogger())
_msg2019(f) = try f(); "" catch e; e isa ArgumentError ? sprint(showerror, e) : rethrow() end

@testset "#2019 bivariate rho12 limit and iteration cap" begin
    near, cap = _I2019.near, _I2019.cap
    fit(; data = near, kw...) = _quiet2019(() -> drm(_F2019, Gaussian(); data, kw...))
    ll(m) = _quiet2019(() -> loglik(m))

    @testset "rho12_guard = 0.999999 gives drmTMB's fit" begin
        m = fit(rho12_guard = 0.999999)
        @test ll(m) ≈ 655.321499 atol = 1e-5
        @test all(≈(0.999999; atol = 1e-12), rho12(m))
        @test m.converged                              # the optimiser finished
        @test convergence_status(m) === :boundary      # ... on the rho12 limit
        @test any(p -> p.kind === :rho12, convergence_info(m).boundary_params)
        @test !is_converged(m)
        # The stored objective is the one with this limit.
        @test m.nll(m.theta) ≈ -ll(m)
    end

    @testset "the default limit is unchanged" begin
        m = fit()
        @test ll(m) ≈ 873.726060 atol = 1e-4
        @test all(≈(0.99999999; atol = 1e-14), rho12(m))
        @test convergence_status(m) === :not_converged
        @test !haskey(m.scales, :rho12_guard)
        a, b = fit(data = cap), fit(data = cap, rho12_guard = 0.99999999)
        @test a.theta == b.theta && a.vcov == b.vcov
    end

    @testset "post-fit functions use the fit's limit" begin
        g = 0.9          # far from the default, so a wrong limit is visible
        m = fit(data = cap, rho12_guard = g)
        eta = coef(m, :rho12)[1]
        @test rho12(m)[1] ≈ g * tanh(eta)
        @test rho12(m; type = :link)[1] ≈ eta
        pr = predict_parameters(m, cap; se = true)[:rho12]
        @test pr.value ≈ rho12(m)
        @test pr.se[1] ≈ g * (1 - tanh(eta)^2) * sqrt(m.vcov[end, end])
        @test predict_parameters(m; type = :link)[:rho12][1] ≈ eta
        @test keys(sigma(m)) == keys(sigma(fit(data = cap)))      # the limit is not a scale
        @test !haskey(DRModels._bridge_dpars(m), "rho12_guard")
        # Refits repeat the limit; a caller can still replace it.
        @test _quiet2019(() -> update(m; data = cap)).theta ≈ m.theta
        @test rho12(_quiet2019(() -> update(m; data = cap, rho12_guard = nothing))) ≈
              rho12(fit(data = cap))
        kw = DRModels._bootstrap_bivariate_refit_kwargs(DRModels._bootstrap_refit_kwargs(m))
        @test kw.rho12_guard == g
        boot = _quiet2019(() -> bootstrap_result(m; data = cap, B = 3, rng = MersenneTwister(1)))
        @test boot.used == 3
    end

    @testset "iterations = 1 returns a not-converged fit" begin
        m = fit(data = cap, iterations = 1)
        @test m isa DrmFit
        @test m.iterations == 1
        @test !m.converged
        @test convergence_status(m) === :not_converged
        @test isfinite(m.loglik) && all(isfinite, m.theta)
        full = fit(data = cap)
        @test convergence_status(full) === :converged
        @test m.loglik < full.loglik
        roomy = fit(data = cap, iterations = 500)
        @test roomy.theta == full.theta && is_converged(roomy)
    end

    @testset "refusals name the keyword" begin
        for bad in (0, 1, 1.5, -0.5, NaN, Inf)
            @test occursin("rho12_guard", _msg2019(() -> fit(data = cap, rho12_guard = bad)))
        end
        @test occursin("iterations", _msg2019(() -> fit(data = cap, iterations = 0)))
        fre = bf(mu1 = @formula(y1 ~ x + (1 | p | g)), mu2 = @formula(y2 ~ x + (1 | p | g)))
        for kw in ((; rho12_guard = 0.999999), (; iterations = 1))
            nm = string(only(keys(kw)))
            @test occursin(nm, _msg2019(() -> fit(; data = cap, method = :REML, kw...)))
            @test occursin(nm, _msg2019(() -> drm(fre, Gaussian(); data = cap, kw...)))
            @test occursin(nm, _msg2019(() -> drm(_F2019, LogNormal(); kw...,
                data = merge(cap, (y1 = exp.(cap.y1), y2 = exp.(cap.y2))))))
        end
        lkj = [drm_prior_lkj(dpar = :rho12, eta = 2.0)]
        @test occursin("rho12_guard", _msg2019(() -> fit(data = cap, priors = lkj, rho12_guard = 0.9)))
        # `DRMControl` keeps its refusal here, and the message names the keyword that works.
        @test occursin("iterations = ", _msg2019(() -> fit(data = cap, control = DRMControl(maxit = 1))))
    end
end
