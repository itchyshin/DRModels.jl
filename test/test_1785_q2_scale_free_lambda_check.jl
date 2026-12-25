# refs #1785. The two-trait REML and ML routes refused a trait covariance Λ when its raw
# condition number reached 1e12. For traits measured in very different units that number is
# only the ratio of the two trait variances. The check is now on the correlation matrix, plus
# a floor on each trait variance relative to that trait's residual variance.
using DRModels
using Test, LinearAlgebra, StableRNGs

const _DM1785 = DRModels

# Dense marginal ML and (unnormalised) REML in 512-bit arithmetic, straight from
# V = Z(K ⊗ Λ)Z' + I ⊗ D with Λ = L L'.
function _dense_1785(prob, Q, L, D)
    setprecision(BigFloat, 512) do
        K = inv(BigFloat.(Matrix(Q)))
        Λ = BigFloat.(L) * BigFloat.(L)'
        n = length(prob.leaf_node)
        V = kron(Matrix{BigFloat}(I, n, n), BigFloat.(D))
        V += kron(K[prob.leaf_node, prob.leaf_node], Λ)
        X = kron(BigFloat.(prob.X), Matrix{BigFloat}(I, 2, 2))
        y = vec(permutedims(BigFloat.(prob.Y)))
        C = cholesky(Symmetric(V))
        W = C.L \ X
        z = C.L \ y
        S = cholesky(Symmetric(W' * W))
        r = z - W * (S \ (W' * z))
        ml = -(2n * log(2 * big(pi)) + logdet(C) + r' * r) / 2
        return Float64(ml), Float64(ml - logdet(S) / 2)
    end
end

@testset "two-trait Λ check does not depend on trait units (refs #1785)" begin
    adm = _DM1785._q2_lambda_admissible
    D = [1.0 0.3; 0.3 1.0]

    @testset "the rule" begin
        @test adm([2e6 0.0; 0.0 1e-6], Matrix(1.0I, 2, 2))
        for c in ((1.0, 1.0), (1e6, 1e-6), (1e-9, 1e3))
            C = Diagonal(collect(c))
            @test adm(C * [1.0 0.99; 0.99 1.0] * C, C * D * C)
            # a correlation within 1e-13 of 1
            @test !adm(C * [1.0 1-1e-13; 1-1e-13 1.0] * C, C * D * C)
            @test !adm(C * [1.0 1.0; 1.0 1.0] * C, C * D * C)
            # one trait variance below, and just above, 1e-12 of its residual variance
            @test !adm(C * Diagonal([1.0, 1e-13]) * C, C * D * C)
            @test adm(C * Diagonal([1.0, 1e-11]) * C, C * D * C)
        end
        @test !adm([1.0 NaN; NaN 1.0], D)
        @test !adm([1.0 2.0; 2.0 1.0], D)
        @test !adm([-1.0 0.0; 0.0 1.0], D)
        # The one-argument check, used for the four-trait flags, still tests cond(Λ).
        @test !adm([2e6 0.0; 0.0 1e-6])
    end

    rng = StableRNG(1785)
    tree = random_balanced_tree(8; branch_length = 0.3)
    K = [0.5^abs(i - j) for i in 1:4, j in 1:4]
    problems = (
        make_coevo_problem_from_covariance(Matrix(1.0I, 2, 2), randn(rng, 4, 2), ones(4, 1);
                                           group = [1, 1, 2, 2]),
        make_coevo_problem_from_covariance(K, randn(rng, 8, 2), hcat(ones(8), randn(rng, 8));
                                           group = repeat(1:4, inner = 2)),
        make_coevo_problem(tree, randn(rng, 8, 2), ones(8, 1)),
    )

    @testset "REML and ML equal the dense calculation at extreme variance ratios" begin
        pairs = ((2e6, 1e-6), (1e8, 1e-11), (1.0, 1e-11), (1e10, 1.0), (1e12, 1.0),
                 (1e12, 1e-11), (1e14, 1.0), (1e14, 1e-11), (1e14, 1e10), (1e16, 1.0))
        # Either trait may have the larger variance.
        for (prob, Q) in problems, r in (0.0, 0.9, -0.98),
            (a, b) in (pairs..., reverse.(pairs)..., (1e-11, 1e-11), (1e14, 1e14))
            L = [sqrt(a) 0.0; r*sqrt(b) sqrt(b * (1 - r^2))]
            Λ = L * L'
            chΛ = Cholesky(LowerTriangular(copy(L)))
            ml, reml = _dense_1785(prob, Q, L, D)
            β0 = prob.X \ prob.Y
            got, β̂, _ = _DM1785._q2_reml_ll(prob, Q, Λ, D, chΛ, β0)
            @test got ≈ reml atol = 1e-9
            @test first(coevo_marginal_cov(prob, Q, β̂, Λ, D)) ≈ ml atol = 1e-9
        end
    end

    @testset "a fit in other units is the same fit" begin
        G = 12
        group = repeat(1:G, inner = 4)
        n = length(group)
        x = randn(rng, n)
        KG = [0.5^abs(i - j) for i in 1:G, j in 1:G]
        U = 0.7 .* (cholesky(Symmetric(KG)).L * randn(rng, G, 2))
        Y = hcat(0.2 .+ 0.3 .* x, -0.1 .+ 0.2 .* x) .+ U[group, :] .+ 0.5 .* randn(rng, n, 2)
        C = Diagonal([1 / 3e3, 3e3])
        X = hcat(ones(n), x)
        p1, Q1 = make_coevo_problem_from_covariance(KG, Y, X; group)
        p2, Q2 = make_coevo_problem_from_covariance(KG, Y * C, X; group)
        Λ0 = Matrix(0.2I, 2, 2)
        for fitter in (_DM1785.fit_coevolution_q2_reml, fit_coevolution_q2_residual)
            f1 = fitter(p1, Q1; Λ0)
            f2 = fitter(p2, Q2; Λ0 = C * Λ0 * C)
            @test f1.converged
            @test f2.converged
            @test cond(f2.Λ) > 1e12
            # The two units multiply to 1, so the Jacobian term is 0.
            @test f2.loglik ≈ f1.loglik atol = 1e-5
            @test C \ f2.Λ / C ≈ f1.Λ rtol = 1e-3
        end
    end
end
