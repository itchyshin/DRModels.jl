# test_q4_exact_prior_logdet.jl: the q = 4 Laplace marginal uses logdet P of the same
# prior precision as its quadratic part (#1790). It used logdet(P + 1e-10 I), so the
# log-likelihood was too high when the among-species covariance Λ was very large.

module TestQ4ExactPriorLogdet

using DRModels
using Test, LinearAlgebra, Random, SparseArrays

# All responses missing: the data say nothing, so the exact marginal log-likelihood is 0
# for every Λ. Both responses at one level, Q = [1] (the issue's example), and on a tree.
function _tree_and_ones(p)
    phy = random_balanced_tree(max(p, 2); branch_length = 0.2)
    o = ones(p, 1)
    return phy, o
end

@testset "q4 marginal: exact logdet P" begin
    β = (mu1 = [0.0], mu2 = [0.0], s1 = [0.0], s2 = [0.0], rho = [0.0])

    @testset "all responses missing: log-likelihood is 0 at any scale of Λ" begin
        phy, o = _tree_and_ones(1)
        prob1 = AugProblem(phy, 1, 1, [1], [0.0], [0.0], o, o, o, o, o, [false], [false])
        Q1 = sparse([1], [1], [1.0], 1, 1)
        for v in (1.0, 1e4, 1e8, 1e10)
            Λ = v * Matrix(1.0I, 4, 4)
            P = prior_precision(Q1, inv(Λ))
            u, ch, _ = estep_mode(prob1, P, β)
            @test abs(DRModels.laplace_ll(prob1, P, β, u, ch)) < 1e-10   # was 2 log 2 at 1e10
            θ = pack_theta(β, Λ)
            @test abs(first(marginal_nll(prob1, Q1, θ))) < 1e-10
            @test abs(first(marginal_and_exact_grad(prob1, Q1, θ))) < 1e-10
            @test DRModels.q4_marginal_diagnostic(prob1, Q1, θ).ok
        end
    end

    Random.seed!(1790)
    p = 8
    phy, o = _tree_and_ones(p)
    prob, Q = make_problem(phy, randn(p), randn(p), o, o, o, o, o)
    lc = [0.2, -0.1, 0.1, -0.3, 0.1, 0.2, 0.0, 0.1, -0.2, 0.1]

    @testset "whitened and unwhitened forms agree on a tree" begin
        Λ = lc_to_Λ(lc)
        P = prior_precision(Q, inv(Λ))
        u, ch, _ = estep_mode(prob, P, β)
        W = DRModels.whitened_prior(Q, cholesky(Symmetric(Λ)).L)
        v = DRModels.u_to_whitened(W, u)
        chw = cholesky(Symmetric(build_Huu(prob, W, v, β)))
        @test DRModels.laplace_ll(prob, W, β, v, chw) ≈
              DRModels.laplace_ll(prob, P, β, u, ch) atol = 1e-10
    end

    @testset "invalid trial steps are rejected, not repaired" begin
        Λ = lc_to_Λ(lc)
        P = prior_precision(Q, inv(Λ))
        u, ch, _ = estep_mode(prob, P, β)
        # indefinite prior precision: one level's diagonal flipped
        Pbad = copy(P); Pbad[1, 1] = -1.0
        @test DRModels.laplace_ll(prob, Pbad, β, u, ch) == -Inf
        # a tree precision that is not positive definite
        Qbad = copy(Q); Qbad[1, 1] = -1.0
        θ = pack_theta(β, Λ)
        W = DRModels.whitened_prior(Qbad, cholesky(Symmetric(Λ)).L)
        v = zeros(4 * prob.n_total)
        @test DRModels.laplace_ll(prob, W, β, v, ch) == -Inf
        # a singular Cholesky factor (its diagonal underflowed to zero)
        W0 = DRModels.whitened_prior(Q, zeros(4, 4))
        @test DRModels.laplace_ll(prob, W0, β, v, ch) == -Inf
        # an overflowing Λ, where the Hessian factor is the identity surrogate
        for l in (250.0, 353.0, 400.0)
            θbig = copy(θ); θbig[(end - 9):(end - 6)] .= l
            @test first(marginal_nll(prob, Q, θbig)) == Inf
            @test first(marginal_and_exact_grad(prob, Q, θbig)) == Inf
        end
        # the objective turns a rejection into +Inf with a NaN gradient
        nll, g, _, _ = marginal_and_exact_grad(prob, Qbad, θ)
        @test nll == Inf && all(isnan, g)
    end
end

end # module
