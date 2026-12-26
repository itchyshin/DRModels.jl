module TestW26BEstepLMContract

using Test, Random, SparseArrays, LinearAlgebra
import DRModels
include(joinpath(@__DIR__, "..", "src", "experimental", "estep_lm.jl"))

@testset "Experimental E-step LM contract" begin
    rng = Random.Xoshiro(26)
    prob, Q, β = gen(8; seed=26)
    other, Q2, β2 = gen(8; seed=26)
    @test (prob.X1, prob.y1, prob.y2, Q, β) == (other.X1, other.y1, other.y2, Q2, β2)
    @test prob.X1[:, 2] == randn(Random.Xoshiro(26), 8)
    P = prior_precision(Q, 10.0 * Matrix{Float64}(I, 4, 4))
    n = 4 * prob.n_total
    u = 0.01 .* randn(rng, n)

    @testset "Both entry points reject malformed inputs" begin
        for call in ((A, z, b) -> build_Huu_expected(prob, A, z, b),
                     (A, z, b) -> estep_lm(prob, A, b; u0=z))
            @test_throws ArgumentError call(P[1:end-1, :], u, β)
            @test_throws ArgumentError call(P, u[2:end], β)
            @test_throws ArgumentError call(P, reshape(u, :, 1), β)
            @test_throws ArgumentError call(P, u, (mu1=β.mu1,))
            for key in keys(β)
                @test_throws ArgumentError call(P, u, merge(β, NamedTuple{(key,)}((Float64[],))))
                b = deepcopy(β)
                b[key][1] = NaN
                @test_throws DomainError call(P, u, b)
            end
            A = copy(P)
            A[1, 2] = 1.0
            @test_throws ArgumentError call(A, u, β)
            A[1, 2] = Inf
            @test_throws DomainError call(A, u, β)
            @test_throws DomainError call(P, fill(-Inf, n), β)
        end
        for options in ((maxiter=0,), (n_newton=-1,), (maxiter=1.5,), (tol=0,),
                        (tol=NaN,), (trust=Inf,), (trust=-1,), (gswitch=-1,),
                        (λmin=0,), (λmax=Inf,), (λmin=2., λmax=1.))
            @test_throws ArgumentError estep_lm(prob, P, β; options...)
        end
        @test_throws DomainError estep_lm(prob, P, β; u0=fill(1000., n))
    end

    @testset "Fisher information and sparse assembly" begin
        for r in (-14., -0.5, 0., 1., 14.)
            z = randn(rng, 4)
            args = (z, 0.2, -0.1, 0.3, -0.2, r)
            F = leaf_fisher(args...)
            @test issymmetric(F)
            @test eigmin(Symmetric(F)) >= -1e-10
            @test F ≈ DRModels.leaf_fisher(args...) rtol=1e-7
        end
        @test_throws DomainError leaf_fisher(zeros(4), 0., 0., -1000., 0., 0.)
        original = copy(P)
        H = build_Huu_expected(prob, P, u, β)
        @test P == original
        @test issparse(H) && issymmetric(H) && isposdef(Symmetric(H))
        @test H ≈ DRModels.build_Huu_expected(prob, P, u, β)
        for (i, j, value) in zip(findnz(H - P)...)
            iszero(value) && continue
            @test cld(i, 4) == cld(j, 4) && cld(i, 4) in prob.leaf_node
        end

        masked = deepcopy(prob)
        masked.obs2[1] = false
        base = 4 * (masked.leaf_node[1] - 1)
        idx = base .+ (1:4)
        marginal = build_Huu_expected(masked, P, u, β) - P
        @test marginal[idx, idx] ≈ Diagonal([exp(-2 * (β.s1[1] + u[base+3])), 0., 2., 0.])
        masked.obs1[1] = false
        @test iszero((build_Huu_expected(masked, P, u, β) - P)[idx, idx])
    end

    @testset "Descent, stopping and observed curvature" begin
        start = copy(u)
        z = u
        for _ in 1:4
            next, _, _ = estep_lm(prob, P, β; u0=z, n_newton=1, trust=0.1)
            @test joint_nll(prob, P, next, β) <= joint_nll(prob, P, z, β)
            @test norm(next - z) <= 0.1 + 1e-12
            z = next
        end
        @test start == u
        @test joint_nll(prob, P, z, β) < joint_nll(prob, P, start, β)
        short = estep_lm(prob, P, β; maxiter=1, diagnostics=true)
        @test !short.converged
        for seed in (7, 26)
            pr, _, b = gen(8; seed)
            result = estep_lm(pr, P, b; tol=1e-5, diagnostics=true)
            @test result.converged && result.gradient_norm < 1e-5
            @test norm(joint_grad(pr, P, result.u, b)) < 1e-5
            @test all(isfinite, result.u) && all(isfinite, nonzeros(result.H))
            @test result.H ≈ build_Huu(pr, P, result.u, b)
            @test result.H * (result.ch \ u) ≈ u
            @test joint_nll(pr, P, result.u, b) < joint_nll(pr, P, zeros(n), b)
            @test length(estep_lm(pr, P, b; u0=result.u, tol=1e-5)) == 3
        end
    end
end

end
