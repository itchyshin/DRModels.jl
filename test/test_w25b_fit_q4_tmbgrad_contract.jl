module W25BFitQ4TmbgradContractTest

using Test, LinearAlgebra, Random, Statistics
import DRModels
const ForwardDiff = DRModels.ForwardDiff
const Optim = DRModels.Optim
const LBFGS = Optim.LBFGS

# Load the actual Newton and joint likelihood helpers without the benchmark's
# optional I/O dependencies or the standalone scripts' driver blocks.
for relative in ("bench/fit_q4_julia.jl", "src/experimental/fit_q4_tmbgrad.jl")
    path = joinpath(@__DIR__, "..", relative)
    lines = String[]
    for line in eachline(path)
        startswith(line, "if abspath(PROGRAM_FILE)") && break
        occursin(r"^(using |import |include\(|main\(\)|run_tests\(\))", line) && continue
        push!(lines, line)
    end
    Base.include_string(@__MODULE__, join(lines, '\n'), path)
end

@testset "q4 TMB gradient contract" begin
    rng = Random.Xoshiro(20261227)
    y1, y2 = 0.2 .* randn(rng, 4), 0.2 .* randn(rng, 4)
    X = ones(4, 1)
    designs = (hcat(X, randn(rng, 4)), X, X, X, X)
    S = [1.0 0.2; 0.2 1.0]
    Q, ld = inv(S), logdet(S)
    idx = [2, 1, 2, 1]
    data = (y1, y2, designs...)
    args = (data..., Q, ld, idx)
    theta = [zeros(6); fill(log(0.3), 4); zeros(6)]
    u = zeros(8)

    @testset "one observation" begin
        row = (0., 0., 0., 0., 0., 1., -2.)
        @test species_data_nll(zeros(4), row...) ≈ log(2π) + 2.5
        for bad in (zeros(3), zeros(5), [0., NaN, 0., 0.])
            @test_throws ArgumentError species_data_nll(bad, row...)
        end
        for i in eachindex(row)
            @test_throws ArgumentError species_data_nll(zeros(4), Base.setindex(row, Inf, i)...)
        end
        for rho in (-1., 1., 1.1)
            @test_throws ArgumentError species_data_nll(zeros(4), Base.setindex(row, rho, 5)...)
        end
    end

    @testset "shared data checks before indexing or Newton" begin
        function reject(d, matrix = Q, ids = idx)
            @test_throws ArgumentError build_H_uu(u, theta, d..., matrix, ids)
            @test_throws ArgumentError frozen_objective(theta, u, d..., matrix, ld, ids)
            for grad in (marginal_and_grad, marginal_and_exact_grad)
                @test_throws ArgumentError grad(theta, d..., matrix, ld, ids)
            end
            for fit in (fit_q4_tmb, fit_q4_tmb_exact)
                @test_throws ArgumentError fit(d..., matrix, ids; theta0 = theta)
            end
        end
        reject((Float64[], Float64[], ntuple(_ -> zeros(0, 1), 5)...), Q, Int[])
        for i in eachindex(data)
            a = data[i]
            reject(Base.setindex(data, i <= 2 ? a[1:3] : a[1:3, :], i))
            reject(Base.setindex(data, fill(NaN, size(a)), i))
        end
        reject(data, ones(2, 3))
        reject(data, [1. Inf; Inf 1.])
        for ids in ([1, 2], [0, 1, 2, 1], [1, 2, 3, 1])
            reject(data, Q, ids)
        end
    end

    @testset "parameters and controls" begin
        for bad in (theta[1:end-1], [theta; 0.], [theta[1:end-1]; Inf])
            @test_throws ArgumentError build_H_uu(u, bad, data..., Q, idx)
            @test_throws ArgumentError frozen_objective(bad, u, args...)
            for grad in (marginal_and_grad, marginal_and_exact_grad)
                @test_throws ArgumentError grad(bad, args...)
            end
            for fit in (fit_q4_tmb, fit_q4_tmb_exact)
                @test_throws ArgumentError fit(data..., S, idx; theta0 = bad)
            end
        end
        for bad in (zeros(7), zeros(9), fill(NaN, 8))
            @test_throws ArgumentError build_H_uu(bad, theta, data..., Q, idx)
            @test_throws ArgumentError frozen_objective(theta, bad, args...)
        end
        @test_throws ArgumentError frozen_objective(theta, u, data..., Q, Inf, idx)
        for grad in (marginal_and_grad, marginal_and_exact_grad)
            @test_throws ArgumentError grad(theta, data..., Q, NaN, idx)
            for count in (0, 1.5, Inf)
                @test_throws ArgumentError grad(theta, args...; n_inner = count)
            end
        end
        for fit in (fit_q4_tmb, fit_q4_tmb_exact)
            @test_throws ArgumentError fit(data..., S, idx; iterations = 0)
            @test_throws ArgumentError fit(data..., S, idx; n_inner = -1)
            @test_throws ArgumentError fit(data..., S, idx; iterations = 1.5)
            @test_throws ArgumentError fit(data..., S, idx; n_inner = NaN)
            for tol in (0, 0., -1., Inf, NaN)
                @test_throws ArgumentError fit(data..., S, idx; g_tol = tol)
            end
        end
    end

    @testset "curvature and gradients" begin
        mode = find_u_hat(theta, args...; n_iter = 8)
        joint = v -> nll_joint(theta, v, args...)
        H = build_H_uu(mode, theta, data..., Q, idx)
        @test H ≈ ForwardDiff.hessian(joint, mode) atol = 1e-10
        frozen = t -> frozen_objective(t, mode, args...)
        @test frozen(theta) ≈ joint(mode) + logdet(H) / 2
        value, cheap = marginal_and_grad(theta, args...; n_inner = 8)
        exact_value, exact = marginal_and_exact_grad(theta, args...; n_inner = 8)
        @test value ≈ exact_value ≈ frozen(theta) - length(mode) * log(2π) / 2
        # Only the exact derivative follows the changing mode.
        profile = t -> frozen_objective(t, find_u_hat(t, args...; n_iter = 8), args...)
        for i in eachindex(theta)
            delta = zeros(length(theta))
            delta[i] = 1e-5
            fd(f) = (f(theta + delta) - f(theta - delta)) / 2e-5
            @test cheap[i] ≈ fd(frozen) atol = 1e-6
            @test exact[i] ≈ fd(profile) atol = 1e-6
        end
    end
end

end
