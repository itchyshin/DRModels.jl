using DRModels, Test, Random, LinearAlgebra

const D = DRModels

# A line-search step can cross the Λ admissibility wall (cond(Λ) > 1e12), where the
# REML objective is Inf and the finite-difference gradient is zeroed. The fit then
# ended with loglik = -Inf. It now restarts from the last accepted finite iterate,
# and if the restart also ends on the wall it reports its last finite iterate. A
# restarted fit is never reported as converged: a better interior optimum can exist.
function _q2_reml_tree_fit(seed; p = 100, branch_length = 0.2, balanced = false)
    gen = balanced ? D.random_balanced_tree : D.random_caterpillar_tree
    phy = gen(p; branch_length = branch_length)
    rng = MersenneTwister(seed)
    Y = randn(rng, p, 2); X = [ones(p) randn(rng, p)]
    prob, Q = D.make_coevo_problem(phy, Y, X)
    return D.fit_coevolution_q2_reml(prob, Q)
end

@testset "q2 REML: restart from the last accepted finite iterate" begin
    # These fits ended at loglik = -Inf before the restart.
    for (seed, kw) in ((40, (;)), (83, (;)),
                       (7, (; p = 128, branch_length = 0.05)),
                       (21, (; p = 256, balanced = true)))
        r = _q2_reml_tree_fit(seed; kw...)
        @test isfinite(r.loglik)
        @test !r.converged
    end
    # The restart itself ends on the wall here: still a finite loglik.
    r = _q2_reml_tree_fit(68; p = 128, branch_length = 0.05)
    @test isfinite(r.loglik)
    @test !r.converged
    # A fit that was already finite never takes the restart branch.
    r = _q2_reml_tree_fit(7)
    @test r.converged
    @test isfinite(r.loglik)
end
