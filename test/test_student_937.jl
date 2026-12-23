# DRModels.jl#937: a Student fit whose ν runs off to the Gaussian limit is not a
# converged fit. Owner decision (25 Oct 2026): restart from a second start, as the
# crossed-intercept route does, and make `is_converged` reject ν above a cutoff or a
# large gradient.
using DRModels
using Test, Random, LinearAlgebra
using Distributions: TDist

function _read_csv_937(name)
    lines = readlines(joinpath(@__DIR__, "fixtures", "lme4", name))
    hdr = [strip(c, '"') for c in split(lines[1], ',')]
    cols = [String[strip(split(l, ',')[j], '"') for l in lines[2:end]] for j in eachindex(hdr)]
    return Dict(Symbol(h) => c for (h, c) in zip(hdr, cols))
end

@testset "Student ν at the Gaussian limit (#937)" begin
    @testset "sleepstudy (1 | Subject), sigma ~ Days: the second start leaves the Gaussian ridge" begin
        ss = _read_csv_937("sleepstudy.csv")
        sleep = (; Reaction = parse.(Float64, ss[:Reaction]), Days = parse.(Float64, ss[:Days]),
                   Subject = ss[:Subject])
        fit = drm(bf(@formula(Reaction ~ Days + (1 | Subject)), @formula(sigma ~ Days),
                     @formula(nu ~ 1)), Student(); data = sleep)
        # The single start used to stop at nu = 1.3e12, logLik -891.912 (the Gaussian
        # fit); the heavy-tailed optimum is -887.513 at nu = 4.57.
        @test loglik(fit) > -887.6
        @test loglik(fit) ≈ -887.5133 atol = 1e-3
        @test fit.scales[:nu][1] < 100
        @test convergence_status(fit) === :converged
        @test is_converged(fit)
    end

    @testset "sleepstudy marginal = :Laplace: no second start yet, but not reported converged" begin
        ss = _read_csv_937("sleepstudy.csv")
        sleep = (; Reaction = parse.(Float64, ss[:Reaction]), Days = parse.(Float64, ss[:Days]),
                   Subject = ss[:Subject])
        # #937 stays open for this route: the fit still ends at the Gaussian limit
        # (logLik -891.912); the status rules must not call it converged.
        fl = drm(bf(@formula(Reaction ~ Days + (1 | Subject)), @formula(sigma ~ Days),
                    @formula(nu ~ 1)), Student(); data = sleep, marginal = :Laplace)
        @test fl.scales[:nu][1] > 1000
        @test loglik(fl) ≈ -891.912 atol = 1e-3
        @test !is_converged(fl)
    end

    @testset "is_converged rejects ν above the cutoff" begin
        Random.seed!(937)
        n = 400; x = randn(n)
        gauss = (; y = 1 .+ 0.5 .* x .+ randn(n), x)             # Gaussian data: ν has no finite MLE
        f = bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1))
        # se = false skips the covariance rules, so the Wald-matrix screens do not
        # catch the limit first.
        fit = drm(f, Student(); data = gauss, se = false)
        @test DRModels._student_nu_boundary(fit) !== nothing
        @test convergence_status(fit) === :boundary
        @test !is_converged(fit)
    end

    @testset "is_converged rejects a large gradient; a tight fit passes" begin
        Random.seed!(938)
        n = 400; x = randn(n)
        heavy = (; y = 1 .+ 0.5 .* x .+ 0.8 .* rand(TDist(4), n), x)
        f = bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(nu ~ 1))
        tight = drm(f, Student(); data = heavy, se = false)
        @test convergence_status(tight) === :converged
        @test norm(gradient(tight), Inf) / n <= 1e-6
        # A loose optimiser tolerance stops with a gradient far above the bar. Since
        # #1218 the raw `fit.converged` flag is unit-free too, so it is already false
        # here, which the shared status rules call :not_converged.
        loose = drm(f, Student(); data = heavy, se = false, g_tol = 1.0)
        @test norm(gradient(loose), Inf) / n > 1e-6
        @test convergence_status(loose) === :not_converged
        @test !is_converged(loose)
    end

    @testset "the second start sets the whole ν block" begin
        ν(X) = 2 .+ exp.(X * DRModels._student_nu_second_start(X))
        x = collect(range(1.0, 10.0; length = 20))
        @test ν(hcat(ones(20), x)) ≈ fill(4.0, 20)
        @test ν(hcat(x .< 5, x .>= 5)) ≈ fill(4.0, 20)      # cell means, no intercept column
        # `nu ~ 0 + x`: log(2) on the slope alone would start at ν = 1026 for x = 10.
        @test maximum(ν(reshape(x, :, 1))) < 10
    end

    @testset "the second start does not depend on the first run's mode cache" begin
        Random.seed!(3)
        g = repeat(1:12, inner = 8); x = randn(96)
        d = (; y = 100 .+ 20 .* x .+ 15 .* randn(12)[g] .+ 10 .* rand(TDist(3), 96), x, g)
        f = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 0 + x))
        fit = drm(f, Student(); data = d)
        @test isfinite(loglik(fit))
        @test drm(f, Student(); data = d).theta == fit.theta
        # The bookkeeping: the cache is zeroed before the second run and the scoring.
        O = DRModels.Optim
        cache = fill(7.0, 1, 2); seen = Float64[]
        nll(θ) = (push!(seen, sum(cache)); cache .= 7.0; sum(abs2, θ .- 1))
        first_run = O.optimize(θ -> sum(abs2, θ .- 1), [30.0], O.LBFGS(), O.Options(iterations = 0))
        best = DRModels._student_second_start(nll, first_run, [0.5], ones(1, 1), 1:1, 1e-8, cache)
        @test O.minimizer(best) ≈ [1.0]
        @test seen[1] == 0 && seen[end] == 0 && seen[end-1] == 0
        @test all(iszero, cache)
    end
end
