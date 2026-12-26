module TestW26BFitEMClosedContract

using Test, Random, LinearAlgebra, SparseArrays
include(joinpath(@__DIR__, "..", "src", "experimental", "fit_em_closed.jl"))

@testset "closed EM contract" begin
    @test !isdefined(@__MODULE__, :βt)  # script demo stayed dormant
    rng = Random.Xoshiro(2606)
    g = 4
    X = ones(4g, 1)
    # Each group has zero means, unit variances and zero cross-product.
    order = randperm(rng, 4g)
    y1 = repeat([-1., -1., 1., 1.], g)[order]
    y2 = repeat([-1., 1., -1., 1.], g)[order]
    group = repeat(1:g, inner=4)[order]
    prob, Q = make_problem_from_Q(Matrix{Float64}(I, g, g), y1, y2, X, X, X, X, X; group)
    β = (mu1=[0.2], mu2=[-0.1], s1=[0.0], s2=[0.0], rho=[0.0])
    Λ = Matrix(0.02I(4))
    u0 = zeros(4g)
    ll, u, ch = marg_warm(prob, Q, β, Λ, u0)

    @testset "invalid inputs" begin
        for k in (0, -1, true, 1.5, Inf)
            @test_throws ArgumentError marg_warm(prob, Q, β, Λ, u0; nit=k)
            @test_throws ArgumentError fit_em_closed(prob, Q, β, Λ; max_em=k)
        end
        for t in (0, -1, NaN, Inf, true, nothing)
            @test_throws ArgumentError fit_em_closed(prob, Q, β, Λ; tol=t)
        end
        asym = copy(Λ)
        asym[2,1] = 0.001
        for A in (ones(3,3), ones(4), asym, zeros(4,4), -Λ, fill(NaN,4,4), fill(Inf,4,4))
            @test_throws ArgumentError marg_warm(prob, Q, β, A, u)
            @test_throws ArgumentError lambda_step(prob, Q, β, A, u, ch, ll)
            @test_throws ArgumentError fit_em_closed(prob, Q, β, A)
        end
        for b in (merge(β, (rho=[Inf],)), merge(β, (mu1=zeros(2),)), (;))
            @test_throws ArgumentError fit_em_closed(prob, Q, b, Λ)
            @test_throws ArgumentError marg_warm(prob, Q, b, Λ, u)
            @test_throws ArgumentError lambda_step(prob, Q, b, Λ, u, ch, ll)
        end
        for v in (zeros(3), fill(NaN, 4g))
            @test_throws ArgumentError marg_warm(prob, Q, β, Λ, v)
            @test_throws ArgumentError lambda_step(prob, Q, β, Λ, v, ch, ll)
        end
        for x in (NaN, Inf, -Inf)
            @test_throws ArgumentError lambda_step(prob, Q, β, Λ, u, ch, x)
        end
        @test_throws ArgumentError lambda_step(prob, Q, β, Λ, u, nothing, ll)
        @test_throws ArgumentError fit_em_closed(prob, Q[2:end,2:end], β, Λ)
        @test_throws ArgumentError marg_warm(prob, Q .* Inf, β, Λ, u)
    end

    @testset "warm mode and covariance ascent" begin
        @test isfinite(ll) && all(isfinite, u) && iszero(u0)
        @test first(marg_warm(prob, Q, β, Λ, u)) ≈ ll atol=1e-7
        A, value, mode, factor = lambda_step(prob, Q, β, Λ, u, ch, ll)
        @test issymmetric(A) && isposdef(A)
        @test isfinite(value) && value >= ll
        @test first(marg_warm(prob, Q, β, A, mode)) ≈ value atol=1e-7
        @test issuccess(factor)
    end

    @testset "backtracking rejects invalid trials" begin
        start = (Λ, ll, u, ch)
        for x in (Inf, -Inf, NaN)
            @test _closed_search(_ -> (x, u, ch), 2Λ, start) === start
        end
        result = _closed_search(2Λ, start) do A
            A[1,1] > 1.8Λ[1,1] ? (Inf, u, ch) : (ll + 1, u, ch)
        end
        @test result[1] ≈ 1.6Λ
        @test result[2] == ll + 1
        @test _closed_search(_ -> throw(PosDefException(1)), 2Λ, start) === start
        @test _closed_search(_ -> (ll, u0, ch), 2Λ, start) === start
        @test _closed_search(_ -> (ll + 1, fill(Inf, 4g), ch), 2Λ, start) === start
        @test_throws InterruptException _closed_search(_ -> throw(InterruptException()), 2Λ, start)
        @test_throws ErrorException _closed_search(_ -> error("unexpected"), 2Λ, start)
    end

    @testset "stopping and return contract" begin
        for seed_scale in (1e-5, 2e-5)
            A = Matrix(seed_scale * I(4))
            fit = fit_em_closed(prob, Q, β, A; max_em=15, tol=1e-6, verbose=false)
            @test keys(fit) == (:β, :Λ, :loglik, :u, :iters, :hist)
            @test 4 <= fit.iters < 15
            @test length(fit.hist) == fit.iters + 1
            @test all(isfinite, fit.hist) && issorted(fit.hist)
            @test fit.loglik == last(fit.hist) > first(fit.hist)
            @test fit.loglik - fit.hist[end-1] < 1e-6
            @test issymmetric(fit.Λ) && isposdef(fit.Λ)
            @test all(isfinite, fit.u) && abs(only(fit.β.mu1)) < 1e-3
        end
        short = fit_em_closed(prob, Q, β, Λ; max_em=1, verbose=false)
        @test short.iters == 1 && length(short.hist) == 2
    end
end

end
