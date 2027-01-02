module TestLocscaleFrontendGradMarginalGuardsW13A

using DRModels, Test, Random, LinearAlgebra, Statistics

const D = DRModels
const rng = Random.Xoshiro(0x13a03)
const nb = Val(:nb2)
const ga = Val(:gamma)
const be = Val(:beta)
const bb = Val(:betabinomial)

# Construct the same raw StatsModels terms consumed by the frontend, without
# loading a separate formula package or fitting a model.
term(s) = D.Term(s)
constant(n) = D.ConstantTerm(n)
function fun(f, args...)
    D.FunctionTerm(f, [args...], Expr(:call, nameof(f), fill(:x, length(args))...))
end
bar(args...) = fun((|), args...)
coupled(tag = term(:p), group = term(:g); coef = constant(1)) =
    bar(bar(coef, tag), group)

@testset "Wave 13A: coupled location-scale frontend" begin
    x, z = term(:x), term(:z)
    re = coupled()
    @test D._ls_group_slot(term(:g)) == (:iid, :g)
    @test D._ls_group_slot(term(:species)) == (:iid, :species)
    @test D._ls_slot_symbol(term(:p), "tag") === :p
    for bad in (constant(1), constant(0), :g, "g", nothing, missing, 2, (term(:g),))
        @test_throws ErrorException D._ls_group_slot(bad)
        @test_throws ErrorException D._ls_slot_symbol(bad, "tag")
    end
    for name in (Symbol(""), Symbol(" "), Symbol("\t"))
        @test_throws ErrorException D._ls_group_slot(term(name))
        @test_throws ErrorException D._ls_parse_coupled(coupled(term(name)))
        @test_throws ErrorException D._ls_parse_coupled(coupled(term(:p), term(name)))
    end
    for bad in (fun(log), fun(log, x), fun(log, x, z), bar(x, z))
        @test_throws ErrorException D._ls_group_slot(bad)
    end
    for bad in (bar(), bar(x), bar(x, z, x), bar(bar(), z),
                bar(bar(x), z), bar(bar(x, z, x), z), bar(x, bar(x, z)))
        @test_throws ErrorException D._ls_parse_coupled(bad)
    end
    for bad in (constant(0), constant(2), x, fun(log, x))
        @test_throws ErrorException D._ls_parse_coupled(coupled(; coef = bad))
    end
    for bad in (constant(0), constant(1), fun(log, x), bar(x, z))
        @test_throws ErrorException D._ls_parse_coupled(coupled(bad))
        @test_throws ErrorException D._ls_parse_coupled(coupled(term(:p), bad))
    end
    fixed, parsed = D._ls_parse_coupled(re)
    @test fixed isa D.ConstantTerm
    @test fixed.n == 1
    @test parsed == (:p, :g, :iid)
    @test D._ls_parse_coupled(x) == (x, nothing)
    @test D._ls_parse_coupled((x, z)) == ((x, z), nothing)
    @test D._ls_parse_coupled((x, re)) == (x, parsed)
    @test D._ls_parse_coupled((re, x, z)) == ((x, z), parsed)
    @test D._ls_parse_coupled((x, re, z)) == ((x, z), parsed)
    @test D._ls_parse_coupled((x, z, re)) == ((x, z), parsed)
    ordinary = bar(constant(1), term(:g))
    @test D._ls_parse_coupled(ordinary) == (ordinary, nothing)
    @test D._ls_coupled_re(x, z) === nothing
    @test D._ls_coupled_re(ordinary, x) === nothing
    @test_throws ErrorException D._ls_parse_coupled((re, re))
    @test_throws ErrorException D._ls_parse_coupled((re, x, coupled(term(:q))))
    @test_throws ErrorException D._ls_coupled_re(re, x)
    @test_throws ErrorException D._ls_coupled_re(z, re)
    @test_throws ErrorException D._ls_coupled_re(re, coupled(term(:q)))
    @test_throws ErrorException D._ls_coupled_re(re, coupled(term(:p), term(:h)))
    lc = D._ls_coupled_re((x, re), (re, z))
    @test lc.group === :g
    @test lc.structkind === :iid
    @test lc.fixed_mu == x
    @test lc.fixed_sigma == z
    for marker in (:phylo, :relmat, :animal, :spatial)
        f = getfield(D, marker)
        slot = fun(f, term(:g))
        @test D._ls_group_slot(slot) == (marker, :g)
        structured = coupled(term(:p), slot)
        @test D._ls_parse_coupled(structured)[2] == (:p, :g, marker)
        @test D._ls_coupled_re(structured, structured).structkind === marker
        @test_throws ErrorException D._ls_coupled_re(re, structured)
        @test_throws ErrorException D._ls_group_slot(fun(f))
        @test_throws ErrorException D._ls_group_slot(fun(f, x, z))
        @test_throws ErrorException D._ls_group_slot(fun(f, constant(1)))
        @test_throws ErrorException D._ls_group_slot(fun(f, term(Symbol(""))))
        @test_throws ErrorException D._ls_group_slot(fun(f, fun(log, x)))
    end
end

function grouping(labels; group = :g, structure = :iid)
    lc = (group = group, structkind = structure)
    D._ls_frontend_grouping(lc, (g = labels,), nothing, nothing, nothing, nothing)
end

@testset "Grouping column validation and iid parity" begin
    for labels in ([1, 2, 1, 3], ["b", "a", "b", "c"], [:b, :a, :b, :c])
        Q, idx, G = grouping(labels)
        @test G == 3
        @test size(Q) == (3, 3)
        @test Matrix(Q) == Matrix{Float64}(I, 3, 3)
        @test length(idx) == length(labels)
        @test idx[1] == idx[3]
        @test idx[1] != idx[2]
        @test sort(unique(idx)) == collect(1:G)
    end
    Q, idx, G = grouping(fill("single", 5))
    @test G == 1
    @test idx == ones(Int, 5)
    @test Q[1, 1] == 1.0
    for bad in (Int[], String[], [1, missing], [1, nothing], [1.0, NaN],
                reshape([1, 2], 2, 1), 1, nothing)
        @test_throws ErrorException grouping(bad)
    end
    # Unusual but valid levels stay accepted.
    for labels in (["", "a"], ["a", "  "])
        @test grouping(labels)[3] == 2
    end
    # Infinite labels are refused by the shared `_group_index` rule.
    for labels in ([Inf, 1.0], [-Inf, 1.0])
        @test_throws ArgumentError grouping(labels)
    end
    for bad in (nothing, "g", 1, Symbol(""), Symbol("  "), :absent)
        @test_throws ErrorException grouping([1, 2]; group = bad)
    end
    @test_throws ErrorException grouping([1, 2]; structure = :unknown)
    @test_throws ErrorException grouping([1, 2]; structure = :phylo)
end

@testset "BetaBinomial frontend rejects undefined proportions" begin
    lc = (fixed_mu = constant(1), fixed_sigma = constant(1))
    f = (response = :s, response2 = :fl)
    design(s, fl) = D._ls_frontend_design(bb, f, lc, (s = s, fl = fl))
    @test_throws ErrorException D._ls_frontend_design(bb, (response = :s, response2 = nothing), lc, (s = [1.0],))
    @test design([0.0, 1.0], [0.0, 1.0])[7] == [0.0, 2.0]   # zero-trial row kept
    @test_throws ErrorException design([floatmax(Float64)], [floatmax(Float64)])
    @test_throws ErrorException design([-1.0], [2.0])
    @test_throws ErrorException design([1.5], [2.0])
    @test_throws ErrorException design([1.0], [-1.0])
    @test_throws ErrorException design([1.0], [0.5])
    @test_throws DimensionMismatch design([1.0, 2.0], [1.0])
    result = design([0.0, 2.0, 1.0], [2.0, 0.0, 3.0])
    @test result[1] == [(0.0, 2.0), (2.0, 2.0), (1.0, 4.0)]
    @test result[6] == [0.0, 1.0, 0.25]
    @test result[7] == [2.0, 2.0, 4.0]
    @test size(result[2], 1) == 3
    @test size(result[3], 1) == 3
end

@testset "Scalar kernel family and predictor domains" begin
    for kind in (Val(:unknown), :nb2, nothing)
        @test_throws ArgumentError D._ls_third(kind, 1.0, 0.0, 0.0)
    end
    for (kind, invalid) in ((nb, (-1.0, NaN, Inf, -Inf, missing)),
                            (ga, (-1.0, 0.0, NaN, Inf, -Inf, missing)),
                            (be, (-1.0, 0.0, 1.0, 1.1, NaN, Inf, missing)))
        for y in invalid
            @test_throws DomainError D._ls_third(kind, y, 0.0, 0.0)
        end
    end
    for y in (1.0, (), (1.0,), (1.0, 2.0, 3.0), [1.0, 2.0], nothing)
        @test_throws ArgumentError D._ls_third(bb, y, 0.0, 0.0)
    end
    for y in ((-1.0, 2.0), (3.0, 2.0), (1.0, -1.0),
              (0.5, 2.0), (1.0, 2.5), (NaN, 2.0), (1.0, Inf), (missing, 1.0))
        @test_throws DomainError D._ls_third(bb, y, 0.0, 0.0)
    end
    for bad in (NaN, Inf, -Inf, missing, nothing, "0")
        @test_throws DomainError D._ls_third(nb, 1.0, bad, 0.0)
        @test_throws DomainError D._ls_third(nb, 1.0, 0.0, bad)
    end
    for ψ in (-1000.0, 1000.0)
        @test_throws DomainError D._ls_third(nb, 1.0, 0.0, ψ)
        @test D._ls_third_values(nb, 1.0, 0.0, ψ) === nothing
    end
    @test D._ls_third_values(nb, 1.0, Inf, 0.0) === nothing
    @test D._ls_third_values(nb, 1.0, 0.0, NaN) === nothing
    @test all(isnan, D._ls_third_optimizer(nb, 1.0, 0.0, 1000.0))
    @test all(isnan, D._ls_third_optimizer(nb, 1.0, Inf, 0.0))
    @test_throws DomainError D._ls_third_optimizer(nb, -1.0, 0.0, 0.0)
    @test D._ls_third_optimizer(nb, 1.0, 0.1, -0.2) == D._ls_third(nb, 1.0, 0.1, -0.2)
    @test D._ls_prior_logdet([1.0 0.0; 0.0 1.0]) == 0.0
    @test D._ls_prior_logdet([1.0 0.5; 0.0 1.0]) === nothing
    @test D._ls_prior_logdet([1.0 2.0; 2.0 1.0]) === nothing
    @test D._ls_prior_logdet([1.0 0.0; 0.0 0.0]) === nothing
    let yy = [1.0, 2.0, 1.0, 2.0], X = ones(4, 1), gi = [1, 1, 2, 2],
        QQ = [1.0 0.0; 0.0 1.0], θ = zeros(5)
        grad(Q) = D._ls_marginal_grad(nb, yy, X, X, gi, 2, Q, θ)
        reference = grad(D.sparse(QQ))
        @test all(isfinite, reference)
        @test grad(QQ) ≈ reference
        @test grad(view(QQ, :, :)) ≈ reference
        @test all(isnan, grad([1.0 0.5; 0.0 1.0]))
        @test all(isnan, grad([1.0 2.0; 2.0 1.0]))
    end
    for (kind, y) in ((nb, 0.0), (ga, 0.1), (be, 0.01), (be, 0.99),
                      (bb, (0.0, 5.0)), (bb, (5.0, 5.0)), (bb, (0.0, 0.0)))
        @test D._ls_check_response(kind, y) === nothing
        @test all(isfinite, D._ls_third(kind, y, 0.1, -0.2))
    end
end

function check_third(kind, y, η, ψ)
    h = 2e-5
    t = D._ls_third(kind, y, η, ψ)
    de = (collect(D._ls_hess(kind, y, η + h, ψ)) .-
          collect(D._ls_hess(kind, y, η - h, ψ))) ./ (2h)
    dp = (collect(D._ls_hess(kind, y, η, ψ + h)) .-
          collect(D._ls_hess(kind, y, η, ψ - h))) ./ (2h)
    @test t isa Tuple
    @test length(t) == 4
    @test all(isfinite, t)
    for j in 1:3
        @test isapprox(t[j], de[j]; rtol = 3e-5, atol = 2e-7)
        @test isapprox(t[j + 1], dp[j]; rtol = 3e-5, atol = 2e-7)
    end
end

@testset "Third derivatives agree with both Hessian difference paths" begin
    for (kind, y) in ((nb, 0.0), (nb, 4.0), (ga, 1.7), (be, 0.37),
                      (bb, (0.0, 6.0)), (bb, (3.0, 7.0)), (bb, (6.0, 6.0)))
        for _ in 1:3
            check_third(kind, y, 0.45randn(rng), 0.35randn(rng))
        end
    end
end

# Independent covariance map; do not use the derivative implementation to
# construct its own reference values.
function covariance(λ)
    L = [exp(λ[1]) 0.0; λ[2] exp(λ[3])]
    return L * transpose(L)
end
function matrix_difference(f, λ, k; h = 1e-5)
    plus, minus = copy(λ), copy(λ)
    plus[k] += h
    minus[k] -= h
    return (f(plus) - f(minus)) / (2h)
end

@testset "Covariance and precision coordinate guards" begin
    for bad in (Float64[], [1.0], [1.0, 2.0], zeros(4), zeros(3, 1), (), (1.0, 2.0))
        @test_throws DimensionMismatch D._dΛ_dλ(bad, 1)
        @test_throws DimensionMismatch D._ls_precision_derivatives(bad)
    end
    for k in (-10, -1, 0, 4, 10)
        @test_throws BoundsError D._dΛ_dλ(zeros(3), k)
    end
    for j in 1:3, bad in (NaN, Inf, -Inf)
        λ = zeros(3)
        λ[j] = bad
        @test_throws DomainError D._dΛ_dλ(λ, 1)
        @test_throws DomainError D._ls_precision_derivatives(λ)
    end
    for bad in ((0.0, missing, 0.0), (0.0, nothing, 0.0), (0.0, "a", 0.0))
        @test_throws DomainError D._dΛ_dλ(bad, 2)
        @test_throws DomainError D._ls_precision_derivatives(bad)
    end
    for j in (1, 3), extreme in (-1000.0, 1000.0)
        λ = zeros(3)
        λ[j] = extreme
        @test_throws DomainError D._dΛ_dλ(λ, 2)
        @test_throws DomainError D._ls_precision_derivatives(λ)
        @test D._ls_precision_values(λ) === nothing
    end
    for λ in ([0.0, 1e200, 0.0], [0.0, -1e200, 0.0])
        @test_throws DomainError D._dΛ_dλ(λ, 1)
        @test_throws DomainError D._ls_precision_derivatives(λ)
    end
    # Individual inverse variances can be representable while the cross
    # exponential or a final factor of two is not.
    for λ in ([300.0, 0.0, 300.0], [-300.0, 0.0, -300.0], [-354.8, 0.0, 0.0])
        @test_throws DomainError D._ls_precision_derivatives(λ)
    end
    @test_throws DomainError D._dΛ_dλ([354.8, 0.0, 0.0], 1)
    cov0 = ([2.0 0.0; 0.0 0.0], [0.0 1.0; 1.0 0.0], [0.0 0.0; 0.0 2.0])
    prec0 = D._ls_precision_derivatives(zeros(3))
    for k in 1:3
        @test D._dΛ_dλ(zeros(3), k) == cov0[k]
        @test prec0[k] == -cov0[k]
        @test D._ls_precision_derivatives((0.0, 0.0, 0.0))[k] == prec0[k]
    end
    @test all(M -> all(isfinite, M), D._ls_precision_derivatives([0.0, 0.4, -12.0]))
    @test all(M -> all(isfinite, M), D._ls_precision_derivatives([0.0, 0.0, 12.0]))
end

@testset "Log-Cholesky finite differences and inverse identity" begin
    for _ in 1:12
        λ = 0.55 .* randn(rng, 3)
        before = copy(λ)
        C = covariance(λ)
        R = inv(C)
        derivs = D._ls_precision_derivatives(λ)
        @test derivs isa Tuple
        @test length(derivs) == 3
        @test isposdef(Symmetric(C))
        for k in 1:3
            dC = D._dΛ_dλ(λ, k)
            dR = derivs[k]
            @test size(dC) == (2, 2)
            @test size(dR) == (2, 2)
            @test issymmetric(dC)
            @test issymmetric(dR)
            @test all(isfinite, dC)
            @test all(isfinite, dR)
            @test isapprox(dC, matrix_difference(covariance, λ, k); rtol = 2e-8, atol = 2e-9)
            @test isapprox(dR, matrix_difference(x -> inv(covariance(x)), λ, k); rtol = 2e-7, atol = 2e-8)
            @test isapprox(dR, -R * dC * R; rtol = 2e-10, atol = 2e-10)
        end
        @test λ == before
    end
end

const y0 = [0.0, 1.0, 2.0, 1.0, 3.0, 2.0]
const e0 = fill(0.25, length(y0))
const p0 = fill(0.15, length(y0))
const g0 = [1, 1, 1, 2, 2, 2]
const zeta = D._ls_canonical_Zeta(length(y0))
const zpsi = D._ls_canonical_Zpsi(length(y0))
const P0 = D.sparse(4.0 * Matrix{Float64}(I, 4, 4))

function marginal(; kind = nb, y = y0, η = e0, ψ = p0, g = g0, G = 2,
                  P = P0, Zη = zeta, Zψ = zpsi, a0 = nothing, tol = 1e-9)
    D._ls_marginal_nll(kind, y, η, ψ, g, G, P, Zη, Zψ; a0 = a0, tol = tol)
end
function infeasible(result, n = 4)
    value, a, ok = result
    @test value == Inf
    @test ok === false
    @test length(a) == n
end

@testset "Marginal dimensions, layouts and domains" begin
    @test_throws ArgumentError marginal(kind = Val(:unknown))
    @test_throws ArgumentError marginal(y = Float64[])
    @test_throws ArgumentError marginal(y = reshape(y0, 3, 2))
    for bad in (0, -1, 1.5, true, typemax(Int))
        @test_throws ArgumentError marginal(G = bad)
    end
    for bad in (-1.0, 0.0, Inf, -Inf, NaN)
        @test_throws ArgumentError marginal(tol = bad)
    end
    for n in (0, 1, 5, 7)
        @test_throws DimensionMismatch marginal(η = zeros(n))
        @test_throws DimensionMismatch marginal(ψ = zeros(n))
        @test_throws DimensionMismatch marginal(g = ones(Int, n))
        @test_throws DimensionMismatch marginal(Zη = zeros(n, 2))
        @test_throws DimensionMismatch marginal(Zψ = zeros(n, 2))
        @test_throws DimensionMismatch marginal(a0 = zeros(n))
    end
    for cols in (0, 1, 3, 4)
        @test_throws DimensionMismatch marginal(Zη = zeros(6, cols))
        @test_throws DimensionMismatch marginal(Zψ = zeros(6, cols))
    end
    # `X * β` with a one-column design and a scalar β is an n × 1 matrix.
    @test marginal(η = reshape(e0, 6, 1))[1] ≈ marginal()[1] rtol = 1e-12
    @test marginal(ψ = reshape(p0, 6, 1))[1] ≈ marginal()[1] rtol = 1e-12
    @test_throws DimensionMismatch marginal(g = reshape(g0, 6, 1))
    @test_throws DimensionMismatch marginal(a0 = zeros(2, 2))
    @test_throws DimensionMismatch marginal(Zη = zeros(6))
    @test_throws DimensionMismatch marginal(Zψ = zeros(6))
    for dims in ((0, 0), (2, 2), (3, 3), (4, 3), (3, 4), (5, 5), (6, 6))
        @test_throws DimensionMismatch marginal(P = zeros(dims))
    end
    @test_throws DimensionMismatch marginal(P = zeros(4))
    for bad in (0, -1, 3, typemax(Int))
        idx = copy(g0)
        idx[end] = bad
        @test_throws ArgumentError marginal(g = idx)
    end
    for idx in (Float64.(g0), fill(true, 6), fill(missing, 6), fill(1.5, 6))
        @test_throws ArgumentError marginal(g = idx)
    end
    for bad in (-1.0, Inf, -Inf, NaN)
        y = copy(y0)
        y[3] = bad
        @test_throws DomainError marginal(y = y)
    end
    @test_throws DomainError marginal(kind = ga)
    @test_throws DomainError marginal(kind = be)
    @test_throws ArgumentError marginal(kind = bb)
    @test D._ls_check_layout(nb, y0, g0, 3, zeta, zpsi, nothing, 1e-9) === nothing
end

@testset "Non-finite and non-SPD trials preserve infeasibility sentinel" begin
    for bad in (NaN, Inf, -Inf)
        v = copy(e0)
        v[2] = bad
        infeasible(marginal(η = v))
        infeasible(marginal(ψ = v))
        start = zeros(4)
        start[3] = bad
        infeasible(marginal(a0 = start))
        Z = copy(zeta)
        Z[3, 2] = bad
        infeasible(marginal(Zη = Z))
        infeasible(marginal(Zψ = Z))
        P = copy(P0)
        P[1, 1] = bad
        infeasible(marginal(P = P))
        infeasible(marginal(P = Matrix(P)))
        @test !D._ls_finite_matrix(P)
        @test !D._ls_finite_matrix(Matrix(P))
    end
    @test D._ls_finite_matrix(P0)
    @test D._ls_finite_matrix(Matrix(P0))
    for A in (zeros(4, 4), ones(4, 4), Matrix(Diagonal([1.0, 1.0, 0.0, 1.0])),
              Matrix(Diagonal([1.0, -1.0, 1.0, 1.0])), -Matrix(P0))
        infeasible(marginal(P = D.sparse(A)))
        infeasible(marginal(P = A))
    end
    A = Matrix(P0)
    A[1, 2] = 0.7
    infeasible(marginal(P = A))
    infeasible(marginal(P = D.sparse(A)))
    infeasible(marginal(P = D.sparse(transpose(A))))
end

@testset "Gaussian mean, Poisson and LogNormal marginal guards" begin
    X = ones(length(y0), 1)
    Q = D.sparse(Matrix{Float64}(I, 2, 2))
    θ = [0.25, 0.15, -log(2.0), 0.0, -log(2.0)]
    badθ = copy(θ)
    badθ[1] = NaN
    for (kind, y, invalid) in ((Val(:gaussian_mean), y0 .- 1.0, (NaN, Inf, -Inf)),
                               (Val(:poisson), y0, (-1.0, NaN, Inf, -Inf)),
                               (Val(:lognormal), y0 .+ 0.5, (-1.0, 0.0, NaN, Inf, -Inf)))
        @test all(isfinite, D._ls_third(kind, y[1], 0.0, 0.0))
        value, _, ok = marginal(kind = kind, y = y)
        @test ok
        @test isfinite(value)
        grad = D._ls_marginal_grad(kind, y, X, X, g0, 2, Q, θ)
        @test length(grad) == length(θ)
        @test all(isfinite, grad)

        for bad in invalid
            yy = copy(y)
            yy[1] = bad
            @test_throws DomainError marginal(kind = kind, y = yy)
            @test_throws DomainError D._ls_marginal_grad(kind, yy, X, X, g0, 2, Q, θ)
        end

        @test all(isnan, D._ls_third_optimizer(kind, y[1], Inf, 0.0))
        @test all(isnan, D._ls_marginal_grad(kind, y, X, X, g0, 2, Q, badθ))
        white = D._ls_whitened_eval(kind, y, X, X, g0, 2, Q, badθ, zeta, zpsi)
        @test length(white.gradient) == length(θ)
        @test all(isnan, white.gradient)
    end
end

@testset "Valid marginal identity, warm starts and finite differences" begin
    result = marginal()
    value, a, ok = result
    @test ok
    @test value isa Float64
    @test isfinite(value)
    @test length(a) == 4
    @test all(isfinite, a)
    @test a != zeros(4)
    warm = marginal(a0 = copy(a))
    @test warm[3]
    @test isapprox(warm[1], value; atol = 2e-8, rtol = 2e-8)
    @test isapprox(warm[2], a; atol = 2e-8, rtol = 2e-8)
    default = D._ls_marginal_nll(nb, y0, e0, p0, g0, 2, P0)
    @test default[3]
    @test isapprox(default[1], value; atol = 1e-10, rtol = 1e-10)
    @test isapprox(default[2], a; atol = 1e-10, rtol = 1e-10)
    mode, ch, converged = D._ls_inner_mode(nb, y0, e0, p0, g0, 2, P0, zeta, zpsi)
    @test converged
    joint = D._ls_joint(nb, y0, e0, p0, g0, mode, P0, zeta, zpsi)
    reference = joint + 0.5logdet(ch) - 0.5logdet(Matrix(P0))
    @test isapprox(value, reference; atol = 2e-9, rtol = 2e-9)
    @test isapprox(mode, a; atol = 2e-9, rtol = 2e-9)

    # Independent groups factorize. Check the objective and its numerical
    # derivatives against the sum of two separately integrated 2-D modes.
    function separate(η, ψ, precision)
        total = 0.0
        for group in 1:2
            ix = findall(==(group), g0)
            slots = (2group - 1):(2group)
            val, _, success = D._ls_marginal_nll(nb, y0[ix], η[ix], ψ[ix],
                ones(Int, length(ix)), 1, precision[slots, slots])
            @test success
            total += val
        end
        return total
    end
    @test isapprox(value, separate(e0, p0, P0); atol = 2e-8, rtol = 2e-8)
    h = 1e-4
    for axis in 1:3
        function evalpoints(t)
            η = axis == 1 ? e0 .+ t : e0
            ψ = axis == 2 ? p0 .+ t : p0
            P = axis == 3 ? exp(t) * P0 : P0
            v, _, success = marginal(η = η, ψ = ψ, P = P)
            @test success
            return v, separate(η, ψ, P)
        end
        vp, sp = evalpoints(h)
        vm, sm = evalpoints(-h)
        fd = (vp - vm) / (2h)
        fdref = (sp - sm) / (2h)
        @test isfinite(fd)
        @test isfinite(fdref)
        @test isapprox(fd, fdref; atol = 3e-5, rtol = 3e-5)
    end

    # With both loadings zero, the Gaussian integral cancels exactly and the
    # marginal reduces to the ordinary conditional likelihood. Its derivative
    # with respect to the prior scale must consequently vanish.
    Z = zeros(length(y0), 2)
    zero_result = marginal(Zη = Z, Zψ = Z)
    @test zero_result[3]
    @test iszero(norm(zero_result[2]))
    zero_joint = D._ls_joint(nb, y0, e0, p0, g0, zeros(4), P0, Z, Z)
    @test isapprox(zero_result[1], zero_joint; atol = 1e-10, rtol = 1e-10)
    vp = marginal(Zη = Z, Zψ = Z, P = exp(h) * P0)
    vm = marginal(Zη = Z, Zψ = Z, P = exp(-h) * P0)
    @test vp[3] && vm[3]
    @test abs((vp[1] - vm[1]) / (2h)) < 1e-8
    for axis in 1:2
        ηp = axis == 1 ? e0 .+ h : e0
        ηm = axis == 1 ? e0 .- h : e0
        ψp = axis == 2 ? p0 .+ h : p0
        ψm = axis == 2 ? p0 .- h : p0
        ap = marginal(η = ηp, ψ = ψp, Zη = Z, Zψ = Z)
        am = marginal(η = ηm, ψ = ψm, Zη = Z, Zψ = Z)
        @test ap[3] && am[3]
        fd = (ap[1] - am[1]) / (2h)
        jp = D._ls_joint(nb, y0, ηp, ψp, g0, zeros(4), P0, Z, Z)
        jm = D._ls_joint(nb, y0, ηm, ψm, g0, zeros(4), P0, Z, Z)
        @test isapprox(fd, (jp - jm) / (2h); atol = 2e-8, rtol = 2e-8)
    end
    @test y0 == [0.0, 1.0, 2.0, 1.0, 3.0, 2.0]
    @test e0 == fill(0.25, 6)
    @test p0 == fill(0.15, 6)
    @test g0 == [1, 1, 1, 2, 2, 2]
    @test Matrix(P0) == 4.0 * Matrix{Float64}(I, 4, 4)
end

@testset "Outer gradient input guards and numerical rejection" begin
    X = ones(6, 1)
    Q = D.sparse(Matrix{Float64}(I, 2, 2))
    θ = [0.25, 0.15, -log(2.0), 0.0, -log(2.0)]
    function gradient(; mu = X, psi = X, group = g0, precision = Q,
                      params = θ, Zη = zeta, Zψ = zpsi, a0 = nothing)
        D._ls_marginal_grad(nb, y0, mu, psi, group, 2, precision, params,
                            Zη, Zψ; a0 = a0)
    end
    @test_throws DimensionMismatch gradient(mu = ones(5, 1))
    @test_throws DimensionMismatch gradient(psi = ones(7, 1))
    @test_throws DimensionMismatch gradient(precision = D.sparse(ones(3, 3)))
    @test_throws DimensionMismatch gradient(params = zeros(4))
    @test_throws DimensionMismatch gradient(params = zeros(6))
    @test_throws DimensionMismatch gradient(Zη = zeros(6, 3))
    @test_throws DimensionMismatch gradient(Zψ = zeros(5, 2))
    @test_throws DimensionMismatch gradient(a0 = zeros(3))
    @test_throws ArgumentError gradient(group = [1, 1, 1, 2, 2, 3])
    for j in 1:5
        bad = copy(θ)
        bad[j] = NaN
        rejected = gradient(params = bad)
        @test length(rejected) == 5
        @test all(isnan, rejected)
    end
    for j in (3, 5), extreme in (-1000.0, 1000.0)
        bad = copy(θ)
        bad[j] = extreme
        @test all(isnan, gradient(params = bad))
    end
    badX = copy(X)
    badX[1] = Inf
    @test all(isnan, gradient(mu = badX))
    @test all(isnan, gradient(psi = badX))
    badQ = copy(Q)
    badQ[1, 1] = Inf
    @test all(isnan, gradient(precision = badQ))
    badZ = copy(zeta)
    badZ[2, 1] = NaN
    @test all(isnan, gradient(Zη = badZ))
    @test all(isnan, gradient(Zψ = badZ))
    @test all(isnan, gradient(a0 = fill(NaN, 4)))

    # The covariance packing here implies exactly P0. Compare the full outer
    # gradient with central differences of the independently assembled NLL.
    analytic = gradient()
    @test length(analytic) == length(θ)
    @test all(isfinite, analytic)
    function objective(t)
        C = covariance(t[3:5])
        P = D.sparse(kron(Matrix{Float64}(I, 2, 2), inv(C)))
        val, _, success = marginal(η = fill(t[1], 6), ψ = fill(t[2], 6), P = P)
        @test success
        return val
    end
    @test isapprox(objective(θ), marginal()[1]; atol = 1e-9, rtol = 1e-9)
    h = 1e-4
    for k in eachindex(θ)
        plus, minus = copy(θ), copy(θ)
        plus[k] += h
        minus[k] -= h
        fd = (objective(plus) - objective(minus)) / (2h)
        @test isfinite(fd)
        @test isapprox(analytic[k], fd; atol = 5e-5, rtol = 5e-5)
    end
end

end # module TestLocscaleFrontendGradMarginalGuardsW13A
