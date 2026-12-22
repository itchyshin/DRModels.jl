# A q = 2 REML fit must not report converged = true beside a non-finite loglik.
# Caterpillar tree, p = 100, branch length 0.2, MersenneTwister(40): L-BFGS stops at an
# inadmissible boundary Lambda (cond >= 1e12) where the objective is Inf; the zeroed
# finite-difference gradient makes Optim.converged true, and the final loglik is -Inf.
using DRModels, Test, Random, LinearAlgebra
const D = DRModels
@testset "q2 REML: converged implies a finite loglik" begin
    p = 100
    phy = D.random_caterpillar_tree(p; branch_length = 0.2)
    rng = MersenneTwister(40)
    Y = randn(rng, p, 2); X = [ones(p) randn(rng, p)]
    prob, Q = D.make_coevo_problem(phy, Y, X)
    r = D.fit_coevolution_q2_reml(prob, Q)
    @test !r.converged || isfinite(r.loglik)
    r.converged && @test isfinite(r.loglik)
end
