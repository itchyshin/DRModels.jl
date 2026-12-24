module TestQ4SparseFisherzUnitfree946

using Test, DRModels, Random, LinearAlgebra

const DM = DRModels

# Independent leaves with a balanced factorial design give all four random
# effects substantial, non-collinear variation. Replicates identify the two
# residual scales separately from the random intercepts. The deliberately
# nonzero mean/scale association also exercises the constrained gradient.
function fixture()
    rng = Random.Xoshiro(9461430)
    p, nrep = 16, 12
    root = p + 1
    edges = [(root, k, 1.0) for k in 1:p]
    phy = DM.make_phy(edges, p; root_index = root,
                      leaf_names = ["L$k" for k in 1:p])
    species = repeat(1:p, inner = nrep)
    n = length(species)
    X = ones(n, 1)
    y1, y2 = zeros(n), zeros(n)
    for k in 1:p
        a, b, c, d = ntuple(j -> isodd((k - 1) >> (j - 1)) ? 1.0 : -1.0, 4)
        m1 = 0.55 + 0.75a
        m2 = -0.35 + 0.65b + 0.12a
        s1 = exp(-0.4 + 0.38c + 0.12a)
        s2 = exp(-0.3 + 0.35d - 0.10b)
        # Random phase preserves the exact within-leaf means, variances and
        # correlation while keeping the data local to this test's RNG.
        phase = 2π * rand(rng)
        for j in 1:nrep
            i = (k - 1) * nrep + j
            t = phase + 2π * j / nrep
            z1, z2 = sqrt(2.0) * cos(t), sqrt(2.0) * sin(t)
            y1[i] = m1 + s1 * z1
            y2[i] = m2 + s2 * (0.2z1 + sqrt(0.96) * z2)
        end
    end
    prob, Q = DM.make_problem(phy, y1, y2, X, X, X, X, X; species = species)
    β0 = (mu1 = [0.1], mu2 = [0.1], s1 = [-0.1], s2 = [-0.1], rho = [0.0])
    Λ0 = Matrix(Diagonal([0.35, 0.30, 0.10, 0.10]))
    return prob, Q, β0, Λ0
end

# Obtain the sum objective and exact score independently of the fit's warm
# cache and Optim diagnostics. Check the numerical definition as well as the
# shared stationarity predicate, in the coordinates actually optimised.
function check_score(prob, Q, fit, fisher; pinned = Int[], stationary)
    if fisher
        x = fit.ψ
        nll, g, _, _ = DM.fz_marginal_and_grad(prob, Q, x)
    else
        x = fit.θ
        nll, g, _, _ = DM.marginal_and_exact_grad(prob, Q, x)
    end
    free = setdiff(eachindex(x), pinned)
    @test isfinite(nll)
    @test all(isfinite, g)
    @test fit.nll ≈ nll rtol = 1e-7 atol = 1e-6
    @test fit.loglik == -fit.nll
    relative = maximum(abs.(g[free]) .* max.(1.0, abs.(x[free]))) / max(1.0, abs(nll))
    @test isfinite(relative)
    @test (relative <= 1e-4) == stationary
    @test DM._scale_relative_stationary(g[free], x[free], nll) == stationary
    return g
end

@testset "q=4 exact-gradient convergence (#946, #1430)" begin
    prob, Q, β0, Λ0 = fixture()
    tight = (g_tol = 1e-6, f_reltol = 1e-13, iterations = 200)

    @testset "well-identified sparse and Fisher-z fits" begin
        sparse = DM.fit_q4_sparse_tmb(prob, Q; β0, Λ0, tight...)
        fisher = DM.fit_q4_sparse_fisherz(prob, Q; β0, Λ0, tight...)
        for (fit, isfisher) in ((sparse, false), (fisher, true))
            @test fit.converged === true
            @test fit.status === :converged
            @test isposdef(Symmetric(fit.Λ))
            @test 0 < fit.iterations < tight.iterations
            check_score(prob, Q, fit, isfisher; stationary = true)
        end
        @test sparse.nll ≈ fisher.nll rtol = 1e-6 atol = 1e-5
        @test DM.fz_psi_to_theta(prob, fisher.ψ) ≈ sparse.θ rtol = 1e-2 atol = 1e-3
    end

    @testset "pinned log-Cholesky coordinates are not stationarity conditions" begin
        lc_zero = [3, 4, 6, 7]
        pinned = (DM.theta_len(prob) - 10) .+ lc_zero
        θ0 = DM.pack_theta(β0, Λ0)
        θ0[pinned] .= 0.08
        start = copy(θ0)
        fit = DM.fit_q4_sparse_tmb(prob, Q; θ0, lc_zero, tight...)
        @test θ0 == start
        @test all(iszero, fit.θ[pinned])
        @test all(iszero, fit.Λ[1:2, 3:4])
        @test fit.converged === true
        @test fit.status === :converged
        g = check_score(prob, Q, fit, false; pinned, stationary = true)
        # The unconstrained score is intentionally nonstationary: including
        # the fixed coordinates would reject this valid constrained optimum.
        @test !DM._scale_relative_stationary(g, fit.θ, fit.nll)
        @test maximum(abs, g[pinned]) > 1e-4 * max(1.0, abs(fit.nll))
    end

    for (name, fitter, isfisher) in (("sparse", DM.fit_q4_sparse_tmb, false),
                                      ("Fisher-z", DM.fit_q4_sparse_fisherz, true))
        @testset "$name iteration cap" begin
            fit = fitter(prob, Q; β0, Λ0, iterations = 1,
                         g_tol = 1e-10, f_reltol = 0.0)
            @test fit.iterations == 1
            @test fit.converged === false
            @test fit.status === :not_converged
            check_score(prob, Q, fit, isfisher; stationary = false)
        end

        @testset "$name premature relative-objective stop" begin
            fit = fitter(prob, Q; β0, Λ0, iterations = 100,
                         g_tol = 1e-10, f_reltol = 1.0)
            # Several successive small relative changes, not the iteration
            # cap or the tight gradient tolerance, terminate this run.
            @test 3 <= fit.iterations < 100
            @test fit.g_residual > 1e-10
            @test fit.converged === false
            @test fit.status === :not_converged
            check_score(prob, Q, fit, isfisher; stationary = false)
        end

        @testset "$name skipping status does not skip stationarity" begin
            fit = fitter(prob, Q; β0, Λ0, iterations = 100, g_tol = 1e-10,
                         f_reltol = 1.0, check_status = false)
            @test fit.converged === false
            @test fit.status === :not_assessed
            check_score(prob, Q, fit, isfisher; stationary = false)
        end
    end
end

end # module TestQ4SparseFisherzUnitfree946
