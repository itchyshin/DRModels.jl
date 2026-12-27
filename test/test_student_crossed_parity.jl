# Parity and regression tests for Student() crossed Laplace (`re_student_crossed`)
# and sibling Student SD-regression routes (`_fit_student_sd_regression`,
# `_fit_student_crossed_laplace`).
using DRModels
using Test, LinearAlgebra, StableRNGs
using Distributions: TDist, logpdf
using ForwardDiff

function _indep_student_crossed_laplace_loglik(d, θ)
    n = length(d.y)
    glvs = sort(unique(d.g))
    hlvs = sort(unique(d.h))
    gmap = Dict(v => i for (i, v) in enumerate(glvs))
    hmap = Dict(v => i for (i, v) in enumerate(hlvs))
    gi = [gmap[v] for v in d.g]
    hi = [hmap[v] for v in d.h]
    G, Hh = length(glvs), length(hlvs)
    q = G + Hh
    X = hcat(ones(n), d.x, Float64.(d.f .== "b"))
    β = θ[1:3]
    σ = exp(θ[4])
    ν = 2 + exp(θ[5])
    sg = exp(θ[6])
    sh = exp(θ[7])
    η0 = X * β
    function joint_nll(b)
        s = zero(eltype(b))
        for i in 1:n
            μ = η0[i] + b[gi[i]] + b[G + hi[i]]
            s -= logpdf(TDist(ν), (d.y[i] - μ) / σ) - log(σ)
        end
        for j in 1:G
            s += 0.5 * (b[j] / sg)^2 + log(sg)
        end
        for j in 1:Hh
            s += 0.5 * (b[G + j] / sh)^2 + log(sh)
        end
        return s
    end
    b = zeros(q)
    for _ in 1:50
        g = ForwardDiff.gradient(joint_nll, b)
        H = ForwardDiff.hessian(joint_nll, b)
        step = H \ g
        b .-= step
        norm(step) < 1e-13 && break
    end
    H = ForwardDiff.hessian(joint_nll, b)
    return -(joint_nll(b) + 0.5 * logdet(Symmetric(H)))
end

function _sd_reg_heavy_tail_data(seed::Int)
    rng = StableRNG(seed)
    G = 18
    per = 10
    n = G * per
    g = repeat(["g$i" for i in 1:G], inner = per)
    zg_g = randn(rng, G)
    zg = repeat(zg_g, inner = per)
    x = repeat(collect(0.0:9.0), G)
    ug = [exp(log(35.0) + 0.3 * zg_g[i]) * randn(rng) for i in 1:G]
    y = 250.0 .+ 10.0 .* x .+ repeat(ug, inner = per) .+ 25.0 .* rand(rng, TDist(4.0), n)
    return (; y, x, g, zg)
end

@testset "Student crossed parity (re_student_crossed) and sibling routes" begin
    @testset "re_student_crossed matches drmTMB and independent Laplace evaluator" begin
        lines = readlines(joinpath(@__DIR__, "fixtures", "student_crossed_inner_stall_1203.csv"))
        rows = [split(l, ',') for l in lines[2:end]]
        d = (y = [parse(Float64, r[1]) for r in rows],
             x = [parse(Float64, r[2]) for r in rows],
             f = String[r[3] for r in rows],
             g = String[r[4] for r in rows],
             h = String[r[5] for r in rows])
        f = bf(@formula(y ~ x + f + (1 | g) + (1 | h)), @formula(sigma ~ 1), @formula(nu ~ 1))
        fit = drm(f, Student(); data = d)

        @test fit.converged
        @test convergence_status(fit) === :converged
        @test is_converged(fit)

        # Recorded drmTMB 0.7.1 scorecard logLik and independent Laplace evaluation
        @test loglikelihood(fit) ≈ -406.76195342254 atol = 1e-8
        @test loglikelihood(fit) ≈ _indep_student_crossed_laplace_loglik(d, fit.theta) atol = 1e-10

        # Stationarity and positive-definite outer Hessian
        g = ForwardDiff.gradient(fit.nll, fit.theta)
        H = ForwardDiff.hessian(fit.nll, fit.theta)
        @test norm(g, Inf) < 1e-7
        @test minimum(eigvals(Symmetric(H))) > 0
        @test all(isfinite, stderror(fit))
        @test all(>(0), stderror(fit))

        # se = false skips Hessian evaluation and leaves vcov as NaN with identical estimates
        fit_nose = drm(f, Student(); data = d, se = false)
        @test fit_nose.converged
        @test fit_nose.theta ≈ fit.theta atol = 1e-12
        @test loglikelihood(fit_nose) ≈ loglikelihood(fit) atol = 1e-12
        @test all(isnan, fit_nose.vcov)
    end

    @testset "Student SD regression escapes Gaussian ν-runoff ridge (#937)" begin
        # On large-scale heavy-tailed data, a single start with fixed sd(g) = 0.5 and
        # ν = 10 used to slide onto the flat ν → ∞ boundary (logLik -884.5017 on seed 3012
        # and -904.1821 on seed 3025) instead of the interior heavy-tailed MLE.
        for (seed, min_ll) in ((3012, -884.2), (3025, -903.6))
            d = _sd_reg_heavy_tail_data(seed)
            fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(nu ~ 1),
                         @formula(sd(g) ~ zg)), Student(); data = d)
            @test fit.converged
            @test convergence_status(fit) === :converged
            @test is_converged(fit)
            @test fit.scales[:nu][1] < 100
            @test loglikelihood(fit) > min_ll
            @test all(isfinite, stderror(fit))
        end
    end

    @testset "Student crossed SD regression honors se = false" begin
        rng = StableRNG(7250)
        n, G, H = 240, 16, 8
        g = ["g$i" for i in rand(rng, 1:G, n)]
        h = ["h$i" for i in rand(rng, 1:H, n)]
        zg_map = Dict("g$i" => randn(rng) for i in 1:G)
        zg = [zg_map[gi] for gi in g]
        x = randn(rng, n)
        ug = Dict("g$i" => exp(-0.5 + 0.3 * zg_map["g$i"]) * randn(rng) for i in 1:G)
        uh = Dict("h$i" => 0.35 * randn(rng) for i in 1:H)
        y = 1.0 .+ 0.5 .* x .+ [ug[gi] + uh[hi] for (gi, hi) in zip(g, h)] .+
            0.5 .* rand(rng, TDist(5.0), n)
        d = (; y, x, g, h, zg)
        f = bf(@formula(y ~ x + (1 | g) + (1 | h)), @formula(sigma ~ 1), @formula(nu ~ 1),
               @formula(sd(g) ~ zg), @formula(sd(h) ~ 1))
        fit = drm(f, Student(); data = d)
        fit_nose = drm(f, Student(); data = d, se = false)
        @test fit.converged
        @test all(isfinite, stderror(fit))
        @test fit_nose.converged
        @test fit_nose.theta ≈ fit.theta atol = 1e-12
        @test all(isnan, fit_nose.vcov)
    end
end
