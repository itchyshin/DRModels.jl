# Closed-form logdet P in the q-trait coevolution marginal (src/coevolution_q.jl).
#
# After whitening, logdet P = q * logdet(Q_cond): exact, and fixed by the tree. The
# objective used to factor Q ⊗ I + 1e-10 I ⊗ L'L on every call (about 35 to 40% of a q = 2
# fit). Now logdet Q_cond is factored once per problem and cached on the CoevoProblem,
# keyed by a hash of Q_cond so a different or edited Q_cond refactors. This file pins:
#   * the cached value equals the exact logdet of Q_cond, and q times it equals the old
#     ridged logdet to the ridge's size;
#   * `coevo_marginal_cov` equals the previous code's values (pinned from main) to 1e-9
#     relative, the size of the old ridge bias, on balanced, caterpillar, unequal-branch
#     and near-zero-branch trees;
#   * q = 2 residual ML and REML fits equal the previous code's loglik on the two
#     well-conditioned trees (the near-zero-branch fit ends on a flat boundary ridge, where
#     two correct runs differ at 1e-4, so it is not pinned);
#   * cache hit, miss and invalidation; a non-positive-definite Q_cond is still rejected;
#     the 7-argument CoevoProblem constructor still works.

using DRModels
using Test, Random, LinearAlgebra, SparseArrays

const D = DRModels

const _Q2_NEWICK = Dict(
    :unequal => "(((A:0.31,B:0.12):0.40,(C:0.55,D:0.07):0.21):0.18,((E:0.23,F:0.64):0.09,((G:0.38,H:0.15):0.52,(I:0.29,J:0.44):0.11):0.33):0.26);",
    :tiny    => "(((A:0.31,B:0.12):1e-7,(C:0.55,D:0.07):0.21):0.18,((E:0.23,F:0.64):0.09,((G:0.38,H:0.15):1e-7,(I:0.29,J:0.44):0.11):0.33):0.26);",
)
_q2_tree(kind::Symbol) =
    kind === :balanced ? random_balanced_tree(32; branch_length = 0.3) :
    kind === :caterpillar ? random_caterpillar_tree(20; branch_length = 0.2) :
    augmented_phy(_Q2_NEWICK[kind])

function _q2_case(kind::Symbol; seed::Int)
    Random.seed!(seed)
    phy = _q2_tree(kind)
    p = phy.n_leaves
    Y = randn(p, 2); X = hcat(ones(p), randn(p))
    prob, Q = make_coevo_problem(phy, Y, X)
    (; phy, prob, Q, X, Y, β = X \ Y)
end
const _Q2_LAMS = ([0.5 0.0; 0.2 0.4], [1.0 0.0; -0.3 0.05], [0.2 0.0; 0.0 0.2])
const _Q2_D = Matrix(Diagonal([0.3, 0.4]) .^ 2)
const _Q2_KINDS = ((:balanced, 21), (:caterpillar, 22), (:unequal, 23), (:tiny, 24))

const _Q2_ML_PINS = Dict(
    (:balanced, 1) => -111.10510125856118, (:balanced, 2) => -106.7663537884983,  (:balanced, 3) => -148.40318452613596,
    (:caterpillar, 1) => -109.67144602907071, (:caterpillar, 2) => -95.46416404199506, (:caterpillar, 3) => -155.4903610434801,
    (:unequal, 1) => -54.59577714348336, (:unequal, 2) => -76.05647435079479, (:unequal, 3) => -77.78325810849351,
    (:tiny, 1) => -38.9707500127735, (:tiny, 2) => -28.998128559372475, (:tiny, 3) => -50.93312776608277,
)

@testset "cached logdet Q_cond equals the exact value; q times it matches the old ridged logdet" begin
    for (kind, seed) in _Q2_KINDS
        c = _q2_case(kind; seed = seed)
        @test isnan(c.prob.ldQ_cache[][2])                       # nothing computed yet
        ld = D._coevo_logdet_Q(c.prob, c.Q)
        @test ld == logdet(cholesky(Symmetric(c.Q)))
        Pw = D.prior_precision(c.Q, Matrix{Float64}(I, 2, 2))   # Q ⊗ I
        old = logdet(cholesky(Symmetric(Pw + 1e-10 * I)))
        kind === :tiny ? (@test isapprox(2ld, old; atol = 1e-6)) : (@test isapprox(2ld, old; rtol = 1e-9))
    end
end

@testset "coevo_marginal_cov equals the previous code's values" begin
    for (kind, seed) in _Q2_KINDS
        c = _q2_case(kind; seed = seed)
        for (i, L) in enumerate(_Q2_LAMS)
            ℓ = first(D.coevo_marginal_cov(c.prob, c.Q, c.β, L * L', _Q2_D))
            @test isapprox(ℓ, _Q2_ML_PINS[(kind, i)]; rtol = 1e-9)
        end
    end
end

@testset "cache: hit, miss on a different Q_cond, miss on an edited Q_cond" begin
    c = _q2_case(:unequal; seed = 23)
    ld = D._coevo_logdet_Q(c.prob, c.Q)
    stored = c.prob.ldQ_cache[]
    @test D._coevo_logdet_Q(c.prob, c.Q) === ld
    @test c.prob.ldQ_cache[] === stored                          # hit: nothing recomputed
    Q2 = 1.5 * c.Q                                               # a different precision
    @test isapprox(D._coevo_logdet_Q(c.prob, Q2), ld + c.prob.N * log(1.5); rtol = 1e-12)
    @test c.prob.ldQ_cache[][1] != stored[1]
    Q3 = copy(c.Q); nonzeros(Q3)[1] *= 1.01                      # edited in place
    @test isapprox(D._coevo_logdet_Q(c.prob, Q3), logdet(cholesky(Symmetric(Q3))); rtol = 1e-12)
    @test D._coevo_logdet_Q(c.prob, c.Q) == ld                   # back to the original
end

@testset "a non-positive-definite Q_cond is rejected, and the 7-argument constructor works" begin
    c = _q2_case(:balanced; seed = 21)
    bad = -c.Q
    @test D._coevo_logdet_Q(c.prob, bad) == Inf
    L = _Q2_LAMS[1]
    @test first(D.coevo_marginal_cov(c.prob, bad, c.β, L * L', _Q2_D)) == -Inf
    p = c.prob
    p2 = D.CoevoProblem(p.q, p.N, p.p, p.k, p.leaf_node, p.Y, p.X)
    @test isnan(p2.ldQ_cache[][2])
    @test first(D.coevo_marginal_cov(p2, c.Q, c.β, L * L', _Q2_D)) ==
          first(D.coevo_marginal_cov(p, c.Q, c.β, L * L', _Q2_D))
end

@testset "q = 2 residual ML and REML fits equal the previous code's loglik" begin
    pins = [
        (:balanced, 21, -78.19320288202125, -82.05948634897932),
        (:unequal,  23, -25.98976316077602, -27.388629495756653),
    ]
    for (kind, seed, ml, reml) in pins
        c = _q2_case(kind; seed = seed)
        f = D.fit_coevolution_q2_residual(c.prob, c.Q)
        @test f.converged
        @test isapprox(f.loglik, ml; rtol = 1e-6)
        r = D.fit_coevolution_q2_reml(c.prob, c.Q)
        @test r.converged
        @test isapprox(r.loglik, reml; rtol = 1e-6)
    end
end
