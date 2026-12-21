using DRModels, Test, Random, LinearAlgebra

const D = DRModels

# A line-search step can cross the Λ admissibility wall (cond(Λ) > 1e12), where the
# REML objective is Inf and the finite-difference gradient is zeroed. The fit then
# ended with loglik = -Inf. It now restarts from the last finite point.
function _q2_reml_caterpillar_fit(seed; p = 100)
    phy = D.random_caterpillar_tree(p; branch_length = 0.2)
    rng = MersenneTwister(seed)
    Y = randn(rng, p, 2); X = [ones(p) randn(rng, p)]
    prob, Q = D.make_coevo_problem(phy, Y, X)
    return D.fit_coevolution_q2_reml(prob, Q)
end

@testset "q2 REML: restart from the last finite point" begin
    # These seeds ended at loglik = -Inf before the restart.
    for seed in (40, 83)
        r = _q2_reml_caterpillar_fit(seed)
        @test isfinite(r.loglik)
    end
    # A fit that was already finite never takes the restart branch.
    r = _q2_reml_caterpillar_fit(7)
    @test r.converged
    @test isfinite(r.loglik)
end
