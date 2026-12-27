# Closed-form logdet P in the Gaussian mean-only phylogenetic route (src/location_only.jl).
#
# P = Q_cond / σ²_phy exactly, so logdet P = -n_keep log σ²_phy + logdet Q_cond, and
# logdet Q_cond is fixed by the tree. The objective used to factor P + 1e-10 I on every
# call (about 38% of the fit time, measured at 500 to 8000 species). This file pins:
#   * the closed form equals the exact logdet of P (rtol 1e-11) and the old ridged value
#     to the ridge's size (rtol 1e-6), on equal, unequal and near-zero-branch trees;
#   * marginal_loglik moves by at most the ridge bias (rtol 1e-8) from the old formula;
#   * ML and REML fits equal the values the previous code produced on the same data
#     (pins below were generated on main before this change);
#   * logdet Q_cond is computed once per problem; a non-positive-definite Q_cond still
#     falls back to the old per-call ridged path and still throws PosDefException.

using DRModels
using Test, Random, LinearAlgebra, SparseArrays

const D = DRModels

# Three trees: equal branches; unequal branches (non-ultrametric); a near-zero internal branch.
const _CF_NEWICK = Dict(
    :unequal => "(((A:0.31,B:0.12):0.40,(C:0.55,D:0.07):0.21):0.18,((E:0.23,F:0.64):0.09,((G:0.38,H:0.15):0.52,(I:0.29,J:0.44):0.11):0.33):0.26);",
    :tiny    => "(((A:0.31,B:0.12):1e-7,(C:0.55,D:0.07):0.21):0.18,((E:0.23,F:0.64):0.09,((G:0.38,H:0.15):1e-7,(I:0.29,J:0.44):0.11):0.33):0.26);",
)

function _cf_tree(kind::Symbol)
    kind === :balanced ? random_balanced_tree(16; branch_length = 0.3) : augmented_phy(_CF_NEWICK[kind])
end

function _cf_case(kind::Symbol; seed::Int)
    Random.seed!(seed)
    phy = _cf_tree(kind)
    p = phy.n_leaves
    species = repeat(1:p, inner = 4)
    n = length(species)
    x = randn(n)
    u = 0.6 .* randn(p)
    y = 0.4 .+ 0.7 .* x .+ u[species] .+ 0.5 .* randn(n)
    (phy = phy, species = species, x = x, y = y, data = (y = y, x = x, species = species))
end

@testset "closed-form logdet P equals the exact value and the old ridged value" begin
    for (kind, seed) in ((:balanced, 11), (:unequal, 12), (:tiny, 13))
        c = _cf_case(kind; seed = seed)
        prob = D.make_loc_problem(c.phy, c.y, hcat(ones(length(c.y)), c.x); species = c.species)
        @test isnan(prob.ldQ_cache[])                       # nothing computed yet
        for s in (1e-3, 0.1, 1.0, 30.0)
            P = (1 / s) * prob.Q_cond
            exact = logdet(cholesky(Symmetric(P)))
            old = logdet(cholesky(Symmetric(P + 1e-10 * I)))
            ld = D._logdet_P(prob, s)
            # A near-zero branch makes Q_cond ill-conditioned (entries near 1e7), so two
            # correct factorisations round differently at about 1e-9 there.
            kind === :tiny ? (@test isapprox(ld, exact; atol = 1e-7)) :
                             (@test isapprox(ld, exact; rtol = 1e-11))
            @test isapprox(ld, old; rtol = 1e-6)
        end
        @test prob.ldQ_cache[] == logdet(cholesky(Symmetric(prob.Q_cond)))   # cached, once
        @test D._logdet_Qcond(prob) === prob.ldQ_cache[]
    end
end

@testset "marginal_loglik moves only by the old ridge bias" begin
    for (kind, seed) in ((:balanced, 11), (:unequal, 12), (:tiny, 13))
        c = _cf_case(kind; seed = seed)
        X = hcat(ones(length(c.y)), c.x)
        prob = D.make_loc_problem(c.phy, c.y, X; species = c.species)
        β = [0.4, 0.7]
        for (sp, se) in ((0.3, 0.25), (1.0, 0.5), (4.0, 0.1))
            _, _, chM, _ = D.build_M(prob, sp, se)
            e = prob.y .- X * β
            quad = dot(e, D.Vinv_mul(prob, chM, se, e))
            P = (1 / sp) * prob.Q_cond
            ldV_old = prob.n * log(se) + logdet(chM) - logdet(cholesky(Symmetric(P + 1e-10 * I)))
            ll_old = -0.5 * (prob.n * log(2π) + ldV_old + quad)
            @test isapprox(D.marginal_loglik(prob, β, sp, se), ll_old; rtol = 1e-8)
        end
    end
end

@testset "build_M keeps returning a usable factor of P (open PRs solve against it)" begin
    c = _cf_case(:unequal; seed = 12)
    prob = D.make_loc_problem(c.phy, c.y, hcat(ones(length(c.y)), c.x); species = c.species)
    P, M, chM, chP = D.build_M(prob, 0.7, 0.3)
    P2, M2, chM2 = D._build_M_noP(prob, 0.7, 0.3)
    @test P == P2 && M == M2 && logdet(chM) == logdet(chM2)
    v = randn(prob.n_keep)
    @test isapprox(P * (chP \ v), v; rtol = 1e-6)
end

@testset "a non-positive-definite Q_cond keeps the old fallback and error" begin
    c = _cf_case(:balanced; seed = 11)
    prob = D.make_loc_problem(c.phy, c.y, hcat(ones(length(c.y)), c.x); species = c.species)
    bad = D.LocOnlyProblem(prob.phy, prob.n_keep, prob.p, prob.n, -prob.Q_cond,
                           prob.leaf_pos, prob.species, prob.y, prob.X, prob.k,
                           prob.S, prob.STS_diag)           # the 12-argument constructor
    @test isnan(bad.ldQ_cache[])
    @test D._logdet_Qcond(bad) == Inf
    @test_throws PosDefException D._logdet_P(bad, 0.5)
    @test_throws PosDefException D.marginal_loglik(bad, [0.4, 0.7], 0.5, 0.25)
end

@testset "ML and REML fits equal the previous code's values" begin
    f = bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1))
    # kind, seed, method, logLik, theta (all from main before the closed form)
    pins = [
        (:balanced, 11, :ML, -55.913997677180085, [0.6491245179631033, 0.7563714657952479, -0.8133628623152703, -0.2575928424981832]),
        (:balanced, 11, :REML, -57.77453730220821, [0.6488806571892387, 0.7592978843766782, -0.8069487660648283, -0.20552353894106837]),
        (:unequal, 12, :ML, -42.952452984492396, [0.25292812014319777, 0.6129775197529068, -0.6419419332844452, 0.029564421447441577]),
        (:unequal, 12, :REML, -44.190180745994084, [0.2474486184864092, 0.6182016850311054, -0.6310854810874998, 0.10956922144994594]),
        (:tiny, 13, :ML, -34.25561905624174, [0.5667465344185936, 0.49192493211105404, -0.8864561128995572, 0.016835154501959253]),
        (:tiny, 13, :REML, -35.81007074292482, [0.5650051503905938, 0.4907544755061691, -0.8722584501887415, 0.08308159054514519]),
    ]
    for (kind, seed, m, ll, th) in pins
        c = _cf_case(kind; seed = seed)
        fit = drm(f, Gaussian(); data = c.data, tree = c.phy, method = m)
        @test fit.converged
        @test isapprox(loglik(fit), ll; rtol = 1e-8)
        @test isapprox(collect(fit.theta), th; atol = 5e-5)
    end
end

# A tree with polytomies: the root has 4 leaf children and two nested 3-child clades.
# Q_cond has fewer than 2p-2 kept nodes here, so nothing may assume a bifurcating tree.
const _CF_POLY = "(A:0.30,B:0.50,C:0.20,D:0.70,(E:0.40,F:0.10,G:0.60):0.35,(H:0.25,I:0.45,J:0.15):0.50);"

@testset "polytomy tree: closed-form logdet P, scale 1e3 oracle, ML and REML fits" begin
    Random.seed!(21)
    phy = augmented_phy(_CF_POLY)
    p = phy.n_leaves
    @test p == 10
    species = repeat(1:p, inner = 4)
    n = length(species)
    x = randn(n)
    u = 0.6 .* randn(p)
    y0 = 0.4 .+ 0.7 .* x .+ u[species] .+ 0.5 .* randn(n)
    X = hcat(ones(n), x)

    # (1) the cached closed form equals the exact logdet of Q_cond / s
    prob0 = D.make_loc_problem(phy, y0, X; species = species)
    @test prob0.n_keep < 2p - 2                          # genuinely multifurcating
    @test isnan(prob0.ldQ_cache[])
    ldQ = logdet(cholesky(Symmetric(prob0.Q_cond)))
    for s in (1e-3, 0.1, 1.0, 30.0, 1e6)
        exact = logdet(cholesky(Symmetric((1 / s) * prob0.Q_cond)))
        @test isapprox(D._logdet_P(prob0, s), exact; rtol = 1e-11)
        @test isapprox(D._logdet_P(prob0, s), -prob0.n_keep * log(s) + ldQ; rtol = 1e-12)
    end
    @test prob0.ldQ_cache[] == ldQ

    # (2) dense Gaussian log-density oracle at data scale 1e3. There P = Q_cond / σ²_phy
    # has entries near 1e-6, so the old 1e-10 ridge is a relative 1e-4 perturbation and
    # the old formula is visibly biased; the closed form must match the dense density.
    scale = 1e3
    ys = scale .* y0
    probs = D.make_loc_problem(phy, ys, X; species = species)
    # Leaf covariance C = (Q_cond^{-1})[leaves, leaves] (root-conditioned, so root path
    # lengths): the covariance the augmented precision encodes.
    C = inv(Matrix(probs.Q_cond))[probs.leaf_pos, probs.leaf_pos]
    Cobs = C[species, species]
    β = scale .* [0.4, 0.7]
    for (sp, se) in ((0.36 * scale^2, 0.25 * scale^2), (scale^2, 0.1 * scale^2))
        V = sp .* Cobs + se * I
        r = ys .- X * β
        ll_dense = -0.5 * (n * log(2π) + logdet(cholesky(Symmetric(V))) + dot(r, V \ r))
        ll = D.marginal_loglik(probs, β, sp, se)
        @test isapprox(ll, ll_dense; rtol = 1e-10)
        # the old ridged formula, for the record: it must be farther from the oracle
        _, _, chM, _ = D.build_M(probs, sp, se)
        quad = dot(r, D.Vinv_mul(probs, chM, se, r))
        ldV_old = n * log(se) + logdet(chM) - logdet(cholesky(Symmetric((1 / sp) * probs.Q_cond + 1e-10 * I)))
        ll_old = -0.5 * (n * log(2π) + ldV_old + quad)
        @test abs(ll - ll_dense) < abs(ll_old - ll_dense)
    end

    # (3) ML and REML fits are finite (data at scale 1e3 and at unit scale)
    f = bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ 1))
    for yy in (y0, ys), m in (:ML, :REML)
        fit = drm(f, Gaussian(); data = (y = yy, x = x, species = species), tree = phy, method = m)
        @test isfinite(loglik(fit))
        @test all(isfinite, collect(fit.theta))
    end
end
