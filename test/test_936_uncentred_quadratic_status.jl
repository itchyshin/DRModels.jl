# refs #936: the status of a fit does not depend on where the origin of a predictor is.
# `year` near 2000 with its square puts the intercept 2000 years away from the data, so its
# standard error is large (about 1e4 here) although the fitted curve is as well estimated as
# with a centred year.
using DRModels
using Test, Logging, LinearAlgebra, StableRNGs, Statistics
import Distributions

@testset "an uncentred quadratic has the status of the centred fit (#936)" begin
    quietly(f) = with_logger(f, NullLogger())
    rng = StableRNG(936)
    n = 120
    year = 2000.0 .+ round.(20 .* (rand(rng, n) .- 0.5))
    c = year .- mean(year)
    s = c ./ std(c)
    g = repeat(1:20, inner = 6)
    eta = 0.5 .+ 0.3 .* s .- 0.2 .* s .^ 2
    y = eta .+ 0.7 .* randn(rng, n)
    d = (; year, c, year2 = year .^ 2, c2 = c .^ 2, g, y,
         yg = y .+ (0.5 .* randn(rng, 20))[g],
         count = [rand(rng, Distributions.Poisson(exp(e + 1))) for e in eta],
         bin = [rand(rng) < 1 / (1 + exp(-e)) ? 1 : 0 for e in eta],
         copy = year .+ 5e-4 .* randn(rng, n))
    G = Gaussian()
    cases = (
        ("year^2", G, bf(@formula(y ~ year + year^2)), bf(@formula(y ~ c + c^2))),
        ("I(year^2)", G, bf(@formula(y ~ year + I(year^2))), bf(@formula(y ~ c + I(c^2)))),
        ("a column that holds the square", G, bf(@formula(y ~ year + year2)), bf(@formula(y ~ c + c2))),
        ("sigma", G, bf(@formula(y ~ year), @formula(sigma ~ year + year^2)),
         bf(@formula(y ~ c), @formula(sigma ~ c + c^2))),
        ("(1 | g)", G, bf(@formula(yg ~ year + year^2 + (1 | g))), bf(@formula(yg ~ c + c^2 + (1 | g)))),
        ("Poisson", Poisson(), bf(@formula(count ~ year + year^2)), bf(@formula(count ~ c + c^2))),
        ("Binomial", Binomial(), bf(@formula(bin ~ year + year^2)), bf(@formula(bin ~ c + c^2))))
    @testset "$label" for (label, fam, raw, centred) in cases
        fit = quietly(() -> drm(raw, fam; data = d))
        ref = quietly(() -> drm(centred, fam; data = d))
        @test loglik(fit) ≈ loglik(ref) atol = 1e-5
        @test convergence_status(ref) === :converged
        @test convergence_status(fit) === :converged
        # Only the verdict changes: the reported errors are those of the raw coefficients.
        @test maximum(stderror(fit)) > 1000
        @test_logs min_level = Logging.Warn loglik(fit)
    end

    @testset "a narrow range of years, and a square held in a column" begin
        t = 2000.0 .+ repeat(-3.0:3.0, 20)
        u = t .- 2000
        z = 0.5 .+ 0.1 .* u .- 0.05 .* u .^ 2 .+ 0.7 .* randn(rng, length(t))
        e = (; t, t2 = t .^ 2, u, z)
        for f in (bf(@formula(z ~ t)), bf(@formula(z ~ t + t2)), bf(@formula(z ~ t + t^2)))
            fit = quietly(() -> drm(f, G; data = e))
            @test convergence_status(fit) === :converged
        end
    end

    @testset "a square held in a column beside an interaction" begin
        # `tr & (year - m)^2` is not in the columns of `tr + year + year2 + tr & year2`, and `dom` is the
        # square of `dose` with `dom & x` but no `dose & x`. Neither may cost the centring of the rest:
        # the covariance stays the ordinary inverse, without the singular-Hessian warning.
        r = StableRNG(1)
        n2 = 300
        year = 2000.0 .+ rand(r, -8:8, n2)
        u = year .- 2000
        dose = Float64.(rand(r, -1:1, n2))
        dom = abs.(dose)
        x, tr = randn(r, n2), Float64.(rand(r, 0:1, n2))
        z = 1 .+ 0.1 .* u .- 0.01 .* u .^ 2 .+ 0.3 .* dose .+ 0.2 .* dom .* (1 .+ x) .+ 0.3 .* x .+ 0.5 .* tr .+
            randn(r, n2)
        e = (; z, year, year2 = year .^ 2, u, u2 = u .^ 2, dose, dom, x, tr, grp = ifelse.(tr .== 1, "b", "a"))
        o = ones(n2)
        X1 = [o tr year e.year2 tr .* e.year2]
        models = (
            (bf(@formula(z ~ tr + year + year2 + tr & year2)), X1),
            (bf(@formula(z ~ grp + year + year2 + grp & year2)), X1),
            (bf(@formula(z ~ year + year2 + x + dose + dom + dom & x)), [o year e.year2 x dose dom dom .* x]))
        for (f, X) in models
            fit = @test_logs min_level = Logging.Warn drm(f, G; data = e)
            exact = Float64.(big(sigma(fit)[1])^2 .* inv(big.(X)' * big.(X)))
            s = sqrt.(diag(exact))
            p = size(X, 2)
            @test maximum(abs.(vcov(fit)[1:p, 1:p] .- exact) ./ (s .* s')) < 1e-3
        end
        fit = quietly(() -> drm(last(models)[1], G; data = e))
        ref = quietly(() -> drm(bf(@formula(z ~ u + u2 + x + dose + dom + dom & x)), G; data = e))
        @test loglik(fit) ≈ loglik(ref) atol = 1e-6
        @test convergence_status(fit) === convergence_status(ref) === :converged
    end

    @testset "what is really wrong is still reported" begin
        # Two predictors that are nearly the same: large errors for any origin. The large error
        # of the uncentred intercept does not hide them.
        ccopy = d.copy .- mean(d.copy)
        for (f, data) in ((bf(@formula(y ~ c + ccopy)), merge(d, (; ccopy))), (bf(@formula(y ~ year + copy)), d))
            @test convergence_status(quietly(() -> drm(f, G; data))) === :degenerate
        end
        fit = quietly(() -> drm(bf(@formula(y ~ year + year^2 + copy)), G; data = d))
        @test convergence_status(fit) !== :converged
        # Three years: rounding in `year^2` leaves no digits for the covariance (the reported standard
        # errors are wrong by any factor, with a warning), so the fit does not read converged.
        t = 2000.0 .+ repeat(-1.0:1.0, 50)
        for seed in 1:4
            e = (; t, z = 1 .+ 0.1 .* (t .- 2000) .+ randn(StableRNG(seed), 150))
            @test convergence_status(quietly(() -> drm(bf(@formula(z ~ t + t^2)), G; data = e))) !== :converged
        end
        # A point that is not the optimum is not converged, whatever its curvature.
        fit = quietly(() -> drm(bf(@formula(y ~ year + year^2)), G; data = d))
        θ = copy(fit.theta)
        θ[1:3] .+= 0.5 .* std(y) .* [mean(year)^2, -2 * mean(year), 1.0] ./ var(year)
        off = DRModels.DrmFit(fit.family, fit.blocks, fit.coefnames, θ, fit.vcov, -fit.nll(θ), fit.nobs,
            true, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
            fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal)
        @test convergence_status(off) === :not_converged
        # 0.02 standard errors short (20 times the tolerance), along the direction in which the raw gradient stays
        # tiny. The status must take the gradient to the centred coordinates of its covariance.
        fit = quietly(() -> drm(bf(@formula(yg ~ year + year^2 + (1 | g))), G; data = d))
        θ = fit.theta .+ 0.02 .* fit.vcov[:, 1] ./ sqrt(fit.vcov[1, 1])
        off = DRModels.DrmFit(fit.family, fit.blocks, fit.coefnames, θ, fit.vcov, -fit.nll(θ), fit.nobs,
            true, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
            fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal)
        @test loglik(fit) - quietly(() -> loglik(off)) > 1e-4
        @test convergence_status(off) === :not_converged
        @test convergence_info(off).max_gradient > 0.01
    end

    @testset "`DRMControl` settings that do not bind keep the finished fit" begin
        # Where the optimiser stalls (OpenBLAS `Haswell` kernel), the fit is finished with Newton
        # steps. A `maxit` that is not reached, and start 1 of `multi_start`, must be finished too.
        f = bf(@formula(yg ~ year + year^2 + (1 | g)))
        fit = quietly(() -> drm(f, G; data = d))
        roomy = quietly(() -> drm(f, G; data = d, control = DRMControl(maxit = 5000)))
        @test roomy.theta == fit.theta
        ms = quietly(() -> drm(f, G; data = d, control = DRMControl(multi_start = 2)))
        @test control_info(ms).start_logliks[1] == quietly(() -> loglik(fit))
        @test convergence_status(roomy) === convergence_status(ms) === :converged
    end

    @testset "an optimiser that stops at the optimum" begin
        # Rounding keeps the gradient above 1e-8 with `year^2`, so the optimiser can stop at the
        # optimum without passing its own test. A limit that the user sets is still reported.
        t = 2000.0 .+ repeat(-3.0:3.0, 20)
        u = t .- 2000
        for seed in 1:4
            pos = exp.(0.5 .+ 0.1 .* u .- 0.05 .* u .^ 2 .+ 0.7 .* randn(StableRNG(seed), length(t)))
            fit = quietly(() -> drm(bf(@formula(pos ~ t + t^2)), Gamma(); data = (; t, pos)))
            ref = quietly(() -> drm(bf(@formula(pos ~ u + u^2)), Gamma(); data = (; u, pos)))
            @test loglik(fit) ≈ loglik(ref) atol = 1e-5
            @test convergence_status(fit) === convergence_status(ref) === :converged
        end
        z = 0.5 .+ 0.1 .* u .- 0.05 .* u .^ 2 .+ 0.7 .* randn(StableRNG(1), length(t))
        fit = quietly(() -> drm(bf(@formula(z ~ t + t^2)), G; data = (; t, z), control = DRMControl(maxit = 1)))
        @test !is_converged(fit)
    end

    @testset "the printout and check_drm agree with the status" begin
        # Rounding alone can leave the raw covariance without positive definiteness (a smallest
        # eigenvalue near -1e-13 beside a variance near 1e10; seeds 910 and 920 on Linux). The printout
        # said "the Hessian is not positive definite" there, below `convergence_status = converged`.
        for seed in (901, 910, 920)
            r = StableRNG(seed)
            n2 = 240
            year = 2000.0 .+ rand(r, -3:3, n2)
            u = (year .- 2000) ./ 3
            g = repeat(1:24, 10)
            x = randn(r, n2)
            eta = 0.6 .+ 0.4 .* u .- 0.4 .* u .^ 2 .+ 0.3 .* x .+ 0.5 .* randn(r, 24)[g]
            y = [Int(rand(r) < 1 / (1 + exp(-e))) for e in eta]
            fit = quietly(() -> drm(bf(@formula(y ~ year + year^2 + x + (1 | g))), Binomial();
                                    data = (; y, year, x, g = string.(g))))
            @test convergence_status(fit) === :converged
            @test !occursin("Wald SEs withheld", sprint(show, MIME"text/plain"(), fit))
            @test coeftable(fit).cols[2] == stderror(fit)      # the errors of the raw coefficients
            @test all(isfinite, coeftable(fit).cols[2])
            report = quietly(() -> check_drm(fit))
            bridge = DRModels.bridge_diagnostics(fit)
            @test report.ok && report.vcov_posdef && report.min_eigval > 0 && isfinite(report.cond)
            @test (bridge.vcov_posdef, bridge.min_eigval, bridge.cond) ==
                  (report.vcov_posdef, report.min_eigval, report.cond)
        end
    end

    @testset "the record of the origin stays internal" begin
        fit = quietly(() -> drm(bf(@formula(y ~ year + year^2)), G; data = d))
        @test sigma(fit) isa Vector{Float64}
        @test keys(DRModels._bridge_dpars(fit)) == Set(["mu", "sigma"])
        plain = quietly(() -> drm(bf(@formula(y ~ c + c^2)), G; data = d))
        @test !haskey(plain.scales, :centring_map)     # nothing is stored when it is not needed
    end
end
