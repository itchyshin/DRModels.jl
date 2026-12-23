# refs #946. The four engines that return a NamedTuple report a `status` next to the
# raw optimiser flag: `:converged` needs the flag AND the shared scale-free gradient
# rule; a zero-filled finite-difference probe is `:boundary`.

using Test, LinearAlgebra, Random
using DRModels

@testset "engine status (refs #946)" begin
    st = DRModels._engine_fit_status
    @test st(true, false, [1e-8, 0.0], [1.0, 2.0], 100.0) === :converged
    @test st(true, false, [0.3, 0.0], [1.0, 2.0], 100.0) === :not_converged
    @test st(false, false, [0.0], [1.0], 100.0) === :not_converged
    @test st(true, true, [0.0], [1.0], 100.0) === :boundary
    @test st(true, false, [0.0], [1.0], Inf) === :not_converged

    rng = MersenneTwister(946)
    G = 10
    group = repeat(1:G, inner = 4)
    n = length(group)
    x = randn(rng, n)
    b = 0.6 .* randn(rng, G, 2)
    y1 = 0.2 .+ 0.3 .* x .+ b[group, 1] .+ 0.4 .* randn(rng, n)
    y2 = -0.1 .+ 0.2 .* x .+ b[group, 2] .+ 0.4 .* randn(rng, n)
    K = Matrix(1.0I, G, G)
    prob, Q = DRModels.make_coevo_problem_from_covariance(K, hcat(y1, y2), hcat(ones(n), x); group)

    for f in (fit_coevolution, fit_coevolution_q2_residual)
        ok = f(prob, Q)
        @test ok.converged
        @test ok.status === :converged
        early = f(prob, Q; g_tol = 10.0)          # raw flag true, gradient large
        @test early.converged
        @test early.status === :not_converged
        # A probe step of 400 on a log scale overflows, so that probe is not finite
        # and the gradient there is stored as 0.
        walled = f(prob, Q; iterations = 0, fd_h = 400.0)
        @test isfinite(walled.loglik)
        @test walled.status === :boundary
    end

    phy = random_balanced_tree(16; branch_length = 0.3)
    species = repeat(1:16, inner = 5)
    m = length(species)
    z = randn(rng, m)
    Xd = hcat(ones(m), z)
    one1 = reshape(ones(m), m, 1)
    u = 0.6 .* randn(rng, 16, 2)
    w1 = 0.3 .+ 0.4 .* z .+ u[species, 1] .+ 0.5 .* randn(rng, m)
    w2 = -0.2 .+ 0.3 .* z .+ u[species, 2] .+ 0.5 .* randn(rng, m)
    aug, Qa = DRModels.make_problem(phy, w1, w2, Xd, Xd, one1, one1, one1; species)
    β0 = (mu1 = [0.3, 0.4], mu2 = [-0.2, 0.3], s1 = [log(0.5)], s2 = [log(0.5)], rho = [0.0])
    for f in (DRModels.fit_q4_sparse_tmb, fit_q4_sparse_fisherz)
        early = f(aug, Qa; β0, Λ0 = Matrix(0.3 * I(4)), g_tol = 1e6)   # stops at the start
        @test early.converged
        @test early.status === :not_converged
    end
end
