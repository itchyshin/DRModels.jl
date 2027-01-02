module W25BQ4EmDenseContractTest

using Test, Random, LinearAlgebra

import DRModels
module Oracle
using LinearAlgebra, Statistics, Random
import ..DRModels
const ForwardDiff = DRModels.ForwardDiff
const Optim = DRModels.Optim
let path = joinpath(@__DIR__, "..", "src", "experimental", "q4_em_dense.jl")
    kept = String[]
    for ln in eachline(path)
        s = strip(ln)
        (startswith(s, "using ") || startswith(s, "import ") || startswith(s, "include(") || s == "main()" || s == "run_tests()") && continue
        push!(kept, ln)
    end
    Base.include_string(@__MODULE__, join(kept, "
"), path)
end
end
using .Oracle: pd_solve, pd_project, Q4Design, Q4Params, interp_params, estep, fit_q4_em

@testset "Dense q=4 EM contract" begin
    @testset "Linear algebra guards" begin
        H = [3.0 1; 1 2]
        g = [1.0, -2.0]
        @test H * pd_solve(H, g) ≈ g
        @test_throws ArgumentError pd_solve(H, [1.0])
        @test_throws ArgumentError pd_solve(H, [Inf, 1.0])
        for M in (zeros(0, 0), ones(2, 3), [1.0 NaN; 0 1], [1.0 0; Inf 1])
            @test_throws ArgumentError pd_solve(M, ones(size(M, 1)))
            @test_throws ArgumentError pd_project(M)
        end
        # A small negative eigenvalue needs a ridge. The second matrix
        # defeats every preset ridge and has a zero diagonal.
        for M in ([-0.1 0; 0 1], [0.0 200; 200 0])
            step = pd_solve(M, g)
            @test all(isfinite, step)
            @test dot(step, g) > 0
        end
        for f in (-1.0, NaN, Inf, -Inf)
            @test_throws ArgumentError pd_project(H; floor=f)
        end
        P = pd_project([1.0 3; 1 1]; floor=0.125)
        @test issymmetric(P)
        @test eigvals(Symmetric(P)) ≈ [0.125, 3.0]
        @test pd_project(H) ≈ H
        @test pd_project(H; floor=0) ≈ H
    end

    Λ = Matrix{Float64}(I, 4, 4)
    par = Q4Params(zeros(1), zeros(1), zeros(1), zeros(1), zeros(1), Λ)
    @testset "Parameter interpolation" begin
        new = Q4Params([1.0], [2.0], [3.0], [4.0], [5.0], 3Λ)
        for α in (0, 0.5, 1)
            mid = interp_params(par, new, α)
            for i in 1:5
                @test getfield(mid, i) ≈ [α * i]
            end
            @test mid.Λ ≈ (1 + 2α) * Λ
        end
        for α in (-0.1, 1.1, NaN, Inf, -Inf)
            @test_throws ArgumentError interp_params(par, new, α)
        end
        bad = Q4Params([1.0], [2.0], [3.0], [4.0], zeros(2), Λ)
        @test_throws ArgumentError interp_params(par, bad, 0.5)
        small = Q4Params([1.0], [2.0], [3.0], [4.0], [5.0], ones(1, 1))
        @test_throws ArgumentError interp_params(par, small, 0.5)
    end

    rng = Random.Xoshiro(20261226)
    p = 8
    y1, y2 = randn(rng, p), randn(rng, p)
    X = ones(p, 1)
    D = Q4Design(X, X, X, X, X)
    Σ = Matrix{Float64}(I, p, p)
    @testset "Observation, design and iteration checks" begin
        for (a, b) in ((Float64[], Float64[]), (y1[2:end], y2),
                       (fill(NaN, p), y2), (y1, fill(Inf, p)))
            @test_throws ArgumentError estep(a, b, D, par, Σ)
            @test_throws ArgumentError fit_q4_em(a, b, D, Σ)
        end
        for i in 1:5
            bad = Q4Design(ntuple(j -> j == i ? ones(p-1, 1) : X, 5)...)
            @test_throws ArgumentError estep(y1, y2, bad, par, Σ)
            @test_throws ArgumentError fit_q4_em(y1, y2, bad, Σ)
        end
        bad = Q4Design(X, X, X, fill(Inf, p, 1), X)
        @test_throws ArgumentError estep(y1, y2, bad, par, Σ)
        @test_throws ArgumentError fit_q4_em(y1, y2, bad, Σ)
        @test_throws ArgumentError fit_q4_em(y1, y2, Q4Design(X, X, X, X, zeros(p, 0)), Σ)
        for β in ([NaN], zeros(2))
            badpar = Q4Params(β, [0.0], [0.0], [0.0], [0.0], Λ)
            @test_throws ArgumentError estep(y1, y2, D, badpar, Σ)
        end
        for L in (zeros(3, 3), -Λ, fill(NaN, 4, 4))
            badpar = Q4Params([0.0], [0.0], [0.0], [0.0], [0.0], L)
            @test_throws ArgumentError estep(y1, y2, D, badpar, Σ)
        end
        for M in (ones(p, p+1), Σ[2:end, 2:end], fill(NaN, p, p))
            @test_throws ArgumentError estep(y1, y2, D, par, M)
            @test_throws ArgumentError fit_q4_em(y1, y2, D, M)
        end
        asym = copy(Σ)
        asym[2, 1] = 0.25
        for M in (asym, -Σ, ones(p, p))
            @test_throws ArgumentError fit_q4_em(y1, y2, D, M)
        end
        for t in (-1.0, NaN, Inf, -Inf)
            @test_throws ArgumentError estep(y1, y2, D, par, Σ; tol=t)
            @test_throws ArgumentError fit_q4_em(y1, y2, D, Σ; tol=t)
        end
        @test_throws ArgumentError estep(y1, y2, D, par, Σ; n_newton=-1)
        @test_throws ArgumentError estep(y1, y2, D, par, Σ; max_iter=-1)
        @test_throws ArgumentError fit_q4_em(y1, y2, D, Σ; max_em=-1)
        @test_throws ArgumentError fit_q4_em(zeros(p), y2, D, Σ)
        # Zero iterations, zero tolerance and rounding-level asymmetry stay accepted.
        @test all(iszero, estep(y1, y2, D, par, Σ; n_newton=0)[1])
        @test fit_q4_em(y1, y2, D, Σ; max_em=0, verbose=false).iters == 0
        @test fit_q4_em(y1, y2, D, Σ; max_em=1, tol=0, verbose=false).iters == 1
        rounded = copy(Σ)
        rounded[2, 1] = 1.0e-9
        @test fit_q4_em(y1, y2, D, rounded; max_em=1, verbose=false).loglik ≈
              fit_q4_em(y1, y2, D, Σ; max_em=1, verbose=false).loglik
        @test estep(y1, y2, D, par, Σ; max_iter=1) ==
              estep(y1, y2, D, par, Σ; n_newton=1)
    end

    @testset "Guarded fit" begin
        fit = fit_q4_em(y1, y2, D, Σ; max_em=100, tol=1e-6, verbose=false)
        @test fit.converged
        @test length(fit.ll_hist) == fit.iters + 1
        @test all(isfinite, fit.ll_hist)
        @test all(diff(fit.ll_hist) .>= 0)
        @test fit.loglik == last(fit.ll_hist) > first(fit.ll_hist)
        @test fit.loglik ≈ Oracle.marginal_ll(y1, y2, D, fit.par, Σ)
        @test isposdef(fit.par.Λ)
    end
end

end
