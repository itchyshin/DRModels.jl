module TestW24BRemlQ4Contract

using Test, DRModels, Random

@testset "q4 REML input and convergence contract" begin
    rng = Random.Xoshiro(20261226)
    p = 8
    phy = DRModels.random_balanced_tree(p; branch_length = 0.2)
    keep = setdiff(1:phy.n_total, [phy.root_index])
    Q_cond = phy.Q_topology[keep, keep]
    pos = Dict(node => i for (i, node) in enumerate(keep))
    leaves = [pos[node] for node in phy.leaf_indices]
    X = ones(p, 1)
    prob = DRModels.AugProblem(phy, length(keep), p, leaves, randn(rng, p),
                               randn(rng, p), X, X, X, X, X)
    phi0 = DRModels.pack_phi(prob, [0.0], [i == j ? 0.01 : 0.0 for i in 1:4, j in 1:4])

    for tol in (0, -1.0, NaN, Inf)
        @test_throws ArgumentError DRModels.fit_q4_reml(prob, Q_cond; phi0, g_tol = tol)
    end
    for iterations in (0, -1)
        @test_throws ArgumentError DRModels.fit_q4_reml(prob, Q_cond; phi0, iterations)
    end
    @test_throws ArgumentError DRModels.fit_q4_reml(prob, Q_cond; phi0, n_newton = -1)
    @test_throws ArgumentError DRModels.eval_q4_reml(prob, Q_cond, phi0; n_newton = -1)
    for bad in (phi0[1:end-1], [phi0; 0.0], [NaN; phi0[2:end]], [phi0[1:end-1]; Inf])
        @test_throws ArgumentError DRModels.fit_q4_reml(prob, Q_cond; phi0 = bad)
        @test_throws ArgumentError DRModels.eval_q4_reml(prob, Q_cond, bad)
    end

    obj = DRModels.eval_q4_reml(prob, Q_cond, phi0)
    @test obj isa NamedTuple
    @test keys(obj) == (:reml_loglik, :raw_reml_ll, :beta, :u, :converged)
    @test isfinite(obj.reml_loglik)

    g_tol = 1e-2
    fit = DRModels.fit_q4_reml(prob, Q_cond; phi0, g_tol, iterations = 20)
    @test fit isa NamedTuple
    @test keys(fit) == (:phi, :beta, :Lambda, :reml_loglik, :ml_loglik,
                        :converged, :iterations, :g_residual, :f_calls, :u_hat)
    @test isfinite(fit.reml_loglik)
    @test !fit.converged || (isfinite(fit.g_residual) && fit.g_residual <= g_tol)
end

end
