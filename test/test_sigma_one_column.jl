# `sigma ~ 0 + z` has one design column, like `sigma ~ 1`, but it is not a constant residual SD.
# Each Gaussian mean-model route must fit it (checked against a dense likelihood that shares no code
# with the route) or refuse it. It must never return the `sigma ~ 1` fit.
using DRModels, Test, Random, LinearAlgebra

function _s1c_dense(V, X, y, b, reml)
    C = cholesky(Symmetric(V)); r = y - X * b; n, p = size(X)
    ml = -(logdet(C) + dot(r, C \ r) + n * log(2π)) / 2
    return reml ? ml - logdet(cholesky(Symmetric(X' * (C \ X)))) / 2 + p * log(2π) / 2 : ml
end

function _s1c_cases()
    rng = MersenneTwister(11); G = 16; m = 7; n = G * m
    g = repeat(1:G, inner = m); h = repeat(1:m, outer = G)
    phy = random_balanced_tree(G; branch_length = 0.25)
    K = DRModels.sigma_phy_dense(phy; σ²_phy = 1.0); s0 = sqrt.(diag(K)); K = Matrix(Symmetric(K ./ (s0 * s0')))
    L = cholesky(Symmetric(K)).L; x = randn(rng, n); z = randn(rng, n); vi = 0.05 .+ 0.1 .* rand(rng, n)
    y = 0.4 .* x .+ (L * randn(rng, G))[g] .+ (0.6 .* (L * randn(rng, G))[g]) .* x .+ 0.7 .* randn(rng, m)[h] .+
        exp.(0.5 .* z) .* randn(rng, n)
    d = (; y, x, z, vi, sp = phy.leaf_names[g], h = string.("h", h))
    ym = Vector{Union{Missing,Float64}}(y); ym[[3, 40, 77]] .= missing; ob = .!ismissing.(ym)
    X = [ones(n) x]; Z = Float64.(g .== (1:G)'); Zh = Float64.(h .== (1:m)'); D = Diagonal(x)
    A = Z * K * Z'; J = Z * Z'; H = Zh * Zh'; e2(t) = exp(2t)
    fit(mu, sig, method; data = d, kw...) = drm(bf(mu, sig), Gaussian(); data, method, kw...)
    c(name, f, V; rows = trues(n)) = (; name, f, V, X = X[rows, :], y = y[rows], z = z[rows], rows)
    return [
        c("phylo", (s, r) -> fit(@formula(y ~ x + phylo(1 | sp)), s, r; tree = phy), t -> e2(t[1]) * A),
        c("phylo, dense", (s, r) -> fit(@formula(y ~ x + phylo(1 | sp)), s, r; tree = phy, algorithm = :lbfgs), t -> e2(t[1]) * A),
        c("phylo, algorithm = :sparse_lbfgs", (s, r) -> fit(@formula(y ~ x + phylo(1 | sp)), s, r; tree = phy, algorithm = :sparse_lbfgs), t -> e2(t[1]) * A),
        c("phylo, algorithm = :em", (s, r) -> fit(@formula(y ~ x + phylo(1 | sp)), s, r; tree = phy, algorithm = :em), t -> e2(t[1]) * A),
        c("phylo, algorithm = :sparse", (s, r) -> fit(@formula(y ~ x + phylo(1 | sp)), s, r; tree = phy, algorithm = :sparse), t -> e2(t[1]) * A),
        c("phylo, missing responses", (s, r) -> fit(@formula(y ~ x + phylo(1 | sp)), s, r; tree = phy, data = merge(d, (; y = ym))),
          t -> (e2(t[1]) * A)[ob, ob]; rows = ob),
        c("phylo(1 + x | sp)", (s, r) -> fit(@formula(y ~ x + phylo(1 + x | sp)), s, r; tree = phy), t -> e2(t[1]) * A + e2(t[2]) * D * A * D),
        c("relmat", (s, r) -> fit(@formula(y ~ x + relmat(1 | sp)), s, r; K), t -> e2(t[1]) * A),
        c("relmat, L-BFGS", (s, r) -> fit(@formula(y ~ x + relmat(1 | sp)), s, r; K, algorithm = :lbfgs), t -> e2(t[1]) * A),
        c("animal", (s, r) -> fit(@formula(y ~ x + animal(1 | sp)), s, r; A = K), t -> e2(t[1]) * A),
        c("(1 | sp)", (s, r) -> fit(@formula(y ~ x + (1 | sp)), s, r), t -> e2(t[1]) * J),
        c("(0 + x | sp)", (s, r) -> fit(@formula(y ~ x + (0 + x | sp)), s, r), t -> e2(t[1]) * D * J * D),
        c("(1 | sp) + (1 | h)", (s, r) -> fit(@formula(y ~ x + (1 | sp) + (1 | h)), s, r), t -> e2(t[1]) * J + e2(t[2]) * H),
        c("phylo + (1 | h)", (s, r) -> fit(@formula(y ~ x + phylo(1 | sp) + (1 | h)), s, r; tree = phy), t -> e2(t[1]) * H + e2(t[2]) * A),      # `(1 | h)` comes first in theta
        c("(1 | sp) + meta_V", (s, r) -> fit(@formula(y ~ x + (1 | sp) + meta_V(vi)), s, r), t -> Diagonal(vi) + e2(t[1]) * J),
    ]
end

@testset "a one-column `sigma` design that is not an intercept" begin
    part, parts = parse.(Int, split(get(ENV, "S1C_PART", "1/1"), "/"))      # to run the cases side by side
    for c in _s1c_cases()[part:parts:end], method in (:ML, :REML)
        @testset "$(c.name), $method" begin
            f = try
                c.f(@formula(sigma ~ 0 + z), method)
            catch e
                e isa ArgumentError || rethrow()
                @test occursin("sigma", sprint(showerror, e))
                nothing
            end
            if f !== nothing
                t = f.theta
                V = Diagonal(exp.(2 .* t[3] .* c.z)) + c.V(t[4:end])
                @test loglikelihood(f) ≈ _s1c_dense(V, c.X, c.y, t[1:2], method === :REML) atol = 1e-5
                @test Dict(f.coefnames)[:sigma] == ["z"]
            end
        end
    end
end
