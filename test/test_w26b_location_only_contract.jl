module TestW26BLocationOnlyContract

using Test, LinearAlgebra, Random
include(joinpath(@__DIR__, "..", "src", "experimental", "location_only.jl"))

@testset "Experimental location-only contract" begin
    @testset "Generator uses a private stream" begin
        before = copy(Random.default_rng())
        a, β, v, r = gen_loc(5; seed=17, nrep=3)
        @test copy(Random.default_rng()) == before
        b = first(gen_loc(5; seed=17, nrep=3))
        @test a.y == b.y && a.X == b.X
        @test a.y != first(gen_loc(5; seed=18, nrep=3)).y
        @test size(a.X) == (15, length(β))
        @test (v, r) == (0.3, 0.2)
        rng = Random.Xoshiro(17)
        randn(rng, a.n_keep)
        @test a.X[:, 2:end] == randn(rng, a.n, a.k-1)
        @test_throws ArgumentError gen_loc(1)
        @test_throws ArgumentError gen_loc(3; nrep=0)
        @test_throws ArgumentError gen_loc(3; nrep=1.5)
        @test_throws ArgumentError gen_loc(3; β_true=Float64[])
        @test_throws ArgumentError gen_loc(3; β_true=[Inf])
    end

    @testset "Observation and optimizer inputs" begin
        phy = random_balanced_tree(3)
        y = [1, 2, 3]
        X = ones(3, 1)
        prob = make_loc_problem(phy, y, X)
        @test_throws ArgumentError make_loc_problem(phy, y, X[1:2, :])
        @test_throws ArgumentError make_loc_problem(phy, y, vec(X))
        @test_throws ArgumentError make_loc_problem(phy, y, zeros(3, 0))
        @test_throws ArgumentError make_loc_problem(phy, Int[], zeros(0, 1); species=Int[])
        @test_throws ArgumentError make_loc_problem(phy, [1, missing, 3], X)
        @test_throws ArgumentError make_loc_problem(phy, [1, NaN, 3], X)
        @test_throws ArgumentError make_loc_problem(phy, y, fill(Inf, 3, 1))
        @test make_loc_problem(phy, y, X; species=[1.0, 2.0, 3.0]).n == 3
        @test make_loc_problem(phy, reshape(y, 3, 1), X).n == 3
        @test em_fit(prob; max_iter=0).iterations == 0
        @test lbfgs_fit(prob; iterations=0).iterations == 0
        @test isfinite(em_fit(prob; max_iter=5, reltol=0).loglik)
        for sp in ([1, 2], [1, 2, 4], [0, 2, 3], [1, 2, 2.5], [1, 2, missing])
            @test_throws ArgumentError make_loc_problem(phy, y, X; species=sp)
        end
        deficient = make_loc_problem(phy, y, ones(3, 2))
        for fit in (em_fit, lbfgs_fit)
            @test_throws ArgumentError fit(deficient)
            @test_throws ArgumentError fit(prob; maxiter=-1)
            @test_throws DomainError fit(prob; tol=NaN)
        end
        for β in ([1, 2], [NaN], 1)
            @test_throws ArgumentError marginal_loglik(prob, β, 1, 1)
            @test_throws ArgumentError em_fit(prob; β0=β)
            @test_throws ArgumentError lbfgs_fit(prob; β0=β)
        end
        for bad in (0, -1, NaN, Inf)
            if bad != 0
                @test_throws DomainError em_fit(prob; reltol=bad)
                @test_throws DomainError lbfgs_fit(prob; g_tol=bad)
            end
            for (v, r) in ((bad, 1), (1, bad))
                @test_throws DomainError build_M(prob, v, r)
                if bad <= 0
                    @test marginal_loglik(prob, [1], v, r) == -Inf
                else
                    @test_throws DomainError marginal_loglik(prob, [1], v, r)
                end
                @test_throws DomainError gen_loc(3; σ²_phy_true=v, σ²_true=r)
                for fit in (em_fit, lbfgs_fit)
                    @test_throws DomainError fit(prob; σ²_phy0=v, σ²0=r)
                end
            end
        end
        @test lbfgs_fit(prob; iterations=5.0).iterations isa Int
        @test em_fit(prob; max_iter=5.0).iterations isa Int
        for bad in (-1, 1.5, true)
            @test_throws ArgumentError em_fit(prob; max_iter=bad)
            @test_throws ArgumentError lbfgs_fit(prob; iterations=bad)
        end
    end

    @testset "Dense covariance and posterior traces" begin
        rng = Random.Xoshiro(413)
        for p in (3, 8)
            phy = random_balanced_tree(p)
            sp = [p, 1, 1, 2, p, 1]
            n = length(sp)
            X = hcat(ones(n), randn(rng, n))
            y = randn(rng, n)
            prob = make_loc_problem(phy, y, X; species=sp)
            Q = Matrix(prob.Q_cond)
            S = Matrix{Float64}(I, prob.n_keep, prob.n_keep)[prob.leaf_pos[sp], :]
            @test Matrix(prob.S) == S
            β = [0.4, -0.3]
            e = y - X * β
            for (v, r) in ((0.7, 0.2), (2.0, 1.0))
                V = v * S * (Q \ S') + r * I
                C = inv(Q / v + S' * S / r)
                _, _, chM, chP = build_M(prob, v, r)
                @test Vinv_mul(prob, chM, r, y) ≈ V \ y rtol=1e-10
                @test Vinv_mul(prob, chM, r, X) ≈ V \ X rtol=1e-10
                @test logdetV_val(prob, r, chM, chP) ≈ logdet(V) atol=1e-10
                ll = -0.5 * (n * log(2π) + logdet(V) + dot(e, V \ e))
                @test marginal_loglik(prob, β, v, r) ≈ ll atol=1e-10
                tq, ts = exact_traces(prob, chM)
                @test tq ≈ tr(Q * C) rtol=1e-10
                @test ts ≈ tr(S * C * S') rtol=1e-10
                @test tq / v + ts / r ≈ prob.n_keep atol=1e-10
            end
        end
    end

    @testset "Both fits recover the balanced two-tip ML solution" begin
        phy = random_balanced_tree(2; branch_length=1.0)
        x = repeat([-1, 1, -1, 1], 2)
        sp = repeat(1:2, inner=4)
        y = 1 .+ 0.4 .* x .+ [-0.5, 0.5][sp] .+ repeat([-0.3, -0.3, 0.3, 0.3], 2)
        prob = make_loc_problem(phy, y, hcat(ones(8), x); species=sp)
        em = em_fit(prob; max_iter=200, reltol=1e-13)
        lb = lbfgs_fit(prob; iterations=200, g_tol=1e-9)
        @test typeof(em) == typeof(lb)
        for fit in (em, lb)
            @test fit isa NamedTuple
            @test fit.converged
            @test fit.iterations isa Int && 1 <= fit.iterations <= 200
            @test fit.β isa Vector{Float64} && all(isfinite, fit.β)
            @test all(t -> t isa Float64 && isfinite(t), (fit.σ²_phy, fit.σ², fit.loglik))
            @test fit.loglik ≈ marginal_loglik(prob, fit.β, fit.σ²_phy, fit.σ²) atol=1e-10
            @test fit.β ≈ [1, 0.4] atol=1e-5
            # Six within-tip contrasts and two normalized tip means.
            @test fit.σ² ≈ 8 * 0.3^2 / 6 atol=1e-5
            @test fit.σ²_phy ≈ 0.5^2 - 0.12 / 4 atol=1e-5
        end
        @test em.loglik ≈ lb.loglik atol=1e-8
        @test em.β ≈ lb.β atol=1e-5
        @test em.σ²_phy ≈ lb.σ²_phy atol=1e-5
        @test em.σ² ≈ lb.σ² atol=1e-5
        @test !em_fit(prob; max_iter=1).converged
    end
end

end
