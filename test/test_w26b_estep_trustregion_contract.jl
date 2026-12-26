module TestW26BEstepTrustRegionContract

using Test, LinearAlgebra, SparseArrays, Random

include(joinpath(@__DIR__, "..", "src", "experimental", "estep_trustregion.jl"))

@testset "Trust-region E-step" begin
    prob, Q, β = gen(8; seed=42)
    P = prior_precision(Q, inv(Λ0))
    n = 4 * prob.n_total

    @testset "Local fixture RNG" begin
        # Isolate the default RNG check from the test runner's task.
        @test fetch(@async begin
            Random.seed!(71)
            expected = rand(UInt64, 4)
            Random.seed!(71)
            gen(8; seed=42)
            rand(UInt64, 4) == expected
        end)
        other, Q2, β2 = gen(8; seed=42)
        @test other.X1[:, 2] == randn(Random.Xoshiro(42), 8)
        @test (other.y1, other.y2, Q2, β2) == (prob.y1, prob.y2, Q, β)
        @test first(gen(8; seed=43)).y1 != prob.y1
    end

    @testset "Invalid inputs" begin
        solve(; kw...) = estep_trustregion(prob, P, β; kw...)
        for bad in (P[1:end-1, :], P[:, 1:end-1], P[1:end-1, 1:end-1])
            @test_throws ArgumentError estep_trustregion(prob, bad, β)
        end
        for bad in (zeros(n-1), zeros(n+1), zeros(n, 1))
            @test_throws ArgumentError solve(u0=bad)
        end
        @test_throws ArgumentError estep_trustregion(prob, P, (mu1=β.mu1,))
        for key in keys(β)
            bad = merge(β, NamedTuple{(key,)}((Float64[],)))
            @test_throws ArgumentError estep_trustregion(prob, P, bad)
        end
        for x in (NaN, Inf, -Inf)
            bad = copy(P)
            nonzeros(bad)[1] = x
            @test_throws DomainError estep_trustregion(prob, bad, β)
            @test_throws DomainError solve(u0=fill(x, n))
            @test_throws DomainError estep_trustregion(prob, P, merge(β, (rho=[x],)))
        end
        @test_throws DomainError estep_trustregion(prob, P, merge(β, (s1=[-1000.0],)))
        malformed = deepcopy(prob)
        malformed.leaf_node[1] = 0
        @test_throws ArgumentError estep_trustregion(malformed, P, β)
        malformed = deepcopy(prob)
        malformed.X1[1, 1] = Inf
        @test_throws DomainError estep_trustregion(malformed, P, β)
        for kw in ((n_newton=0,), (maxiter=-1,), (maxiter=1.5,), (tol=0,),
                   (tol=NaN,), (tol=Inf,), (Δ0=-1,), (Δ0=0,), (Δ0=Inf,),
                   (Δmax=0.5,), (Δ_max=NaN,), (Δmax=Inf,), (η=-0.1,), (η=1,), (η=NaN,))
            @test_throws ArgumentError solve(; kw...)
        end
    end

    @testset "Clipping, growth cap and log-density" begin
        start = 0.01 .* randn(Random.Xoshiro(11), n)
        original = copy(start)
        previous = start
        radius = 1e-5
        cap = 3radius
        # Replay prefixes so each run retains the radius updates of earlier steps.
        for k in 1:5
            u, _, _ = estep_trustregion(prob, P, β; u0=start, maxiter=k, Δ0=radius, Δ_max=cap)
            @test norm(u - previous) ≈ min(2^(k-1)*radius, cap) rtol=1e-7
            @test -joint_nll(prob, P, u, β) > -joint_nll(prob, P, previous, β)
            previous = u
        end
        # With no representable change, reject the trial and keep the warm start.
        stalled, _, _ = estep_trustregion(prob, P, β; u0=start, Δ0=1e-100)
        @test stalled == original
        @test start == original
        @test first(estep_trustregion(prob, P, β; u0=start, n_newton=5,
                                      Δ0=radius, Δmax=cap)) == previous
    end

    @testset "Small trees and stationary warm starts" begin
        for p in (6, 10)
            a, q, b = gen(p; seed=100+p)
            precision = prior_precision(q, 10.0 * Matrix{Float64}(I, 4, 4))
            u, ch, H = estep_trustregion(a, precision, b; tol=1e-6)
            @test norm(joint_grad(a, precision, u, b)) < 1e-6
            @test joint_nll(a, precision, u, b) < joint_nll(a, precision, zeros(length(u)), b)
            @test H == build_Huu(a, precision, u, b)
            @test issuccess(ch)
            @test first(estep_trustregion(a, precision, b; u0=u, tol=1e-6)) == u
        end
    end
end

end
