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

    @testset "what is really wrong is still reported" begin
        # Two predictors that are nearly the same: large errors for any origin. The large error
        # of the uncentred intercept does not hide them.
        ccopy = d.copy .- mean(d.copy)
        for (f, data) in ((bf(@formula(y ~ c + ccopy)), merge(d, (; ccopy))), (bf(@formula(y ~ year + copy)), d))
            @test convergence_status(quietly(() -> drm(f, G; data))) === :degenerate
        end
        fit = quietly(() -> drm(bf(@formula(y ~ year + year^2 + copy)), G; data = d))
        @test convergence_status(fit) !== :converged
        # A point that is not the optimum is not converged, whatever its curvature.
        fit = quietly(() -> drm(bf(@formula(y ~ year + year^2)), G; data = d))
        θ = copy(fit.theta)
        θ[1:3] .+= 0.5 .* std(y) .* [mean(year)^2, -2 * mean(year), 1.0] ./ var(year)
        off = DRModels.DrmFit(fit.family, fit.blocks, fit.coefnames, θ, fit.vcov, -fit.nll(θ), fit.nobs,
            true, fit.means, fit.obs, fit.scales, fit.formula, fit.nll, fit.nllgrad, fit.ranef,
            fit.estim_method, fit.reml_loglik, fit.ml_loglik, fit.marginal)
        @test convergence_status(off) === :not_converged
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

    @testset "the record of the origin stays internal" begin
        fit = quietly(() -> drm(bf(@formula(y ~ year + year^2)), G; data = d))
        @test sigma(fit) isa Vector{Float64}
        @test keys(DRModels._bridge_dpars(fit)) == Set(["mu", "sigma"])
        plain = quietly(() -> drm(bf(@formula(y ~ c + c^2)), G; data = d))
        @test !haskey(plain.scales, :centring_map)     # nothing is stored when it is not needed
    end
end
