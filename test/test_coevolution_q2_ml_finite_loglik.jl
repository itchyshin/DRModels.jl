using DRModels, Test, Random, LinearAlgebra

const D = DRModels

# `fit_coevolution_q2_residual` (ML) could end with loglik = -Inf in two ways:
# (A) the optimiser reached a boundary optimum where its own factored objective is
#     finite, but the final evaluation used the matrix form, which rejects
#     cond(Λ) > 1e12; (B) a line-search step jumped to a huge Λ where the objective
#     is Inf and the zeroed finite-difference gradient reads as stationary.
function _q2_ml_tree_fit(seed; p, branch_length, balanced = true)
    gen = balanced ? D.random_balanced_tree : D.random_caterpillar_tree
    phy = gen(p; branch_length = branch_length)
    rng = MersenneTwister(seed)
    Y = randn(rng, p, 2); X = [ones(p) randn(rng, p)]
    prob, Q = D.make_coevo_problem(phy, Y, X)
    return D.fit_coevolution_q2_residual(prob, Q)
end

@testset "q2 ML: finite loglik at a boundary optimum and after a line-search jump" begin
    # (A) boundary optimum. A seed gives different data on different Julia versions (all
    # five end inadmissible on 1.12.6, none on 1.10.14), so test the rule: the loglik is
    # finite, and an inadmissible Λ̂ is never reported as converged.
    for seed in (3, 29, 32, 52, 77)
        r = _q2_ml_tree_fit(seed; p = 64, branch_length = 1.0)
        admissible = D._q2_lambda_admissible(Matrix{Float64}(r.Λ))
        @test isfinite(r.loglik)
        @test admissible || !r.converged
    end
    # (B) line-search jump: the restart ends at a finite loglik.
    r = _q2_ml_tree_fit(41; p = 100, branch_length = 0.05)
    @test isfinite(r.loglik)
    # An ordinary fit is finite, admissible and converged.
    r = _q2_ml_tree_fit(1; p = 64, branch_length = 0.2)
    @test isfinite(r.loglik)
    @test r.converged
    @test D._q2_lambda_admissible(Matrix{Float64}(r.Λ))
end
