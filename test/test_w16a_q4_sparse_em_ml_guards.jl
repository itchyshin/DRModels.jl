module TestW16aQ4ProblemRows

using Test, Random, LinearAlgebra, SparseArrays, DRModels

@testset "q=4 problem builders check their rows" begin
    rng = Random.Xoshiro(160401)
    p = 4
    phy = DRModels.random_balanced_tree(p; branch_length = 0.2)
    X = ones(p, 1)
    y1 = randn(rng, p)
    y2 = randn(rng, p)
    build(a = y1, b = y2; designs = (X, X, X, X, X), kw...) =
        DRModels.make_problem(phy, a, b, designs...; kw...)

    prob, _ = build()
    @test prob.leaf_node == build(; species = collect(1:p))[1].leaf_node

    # Replicate rows need `species`; without it the extra rows were dropped.
    X2 = ones(2p, 1)
    X2s = (X2, X2, X2, X2, X2)
    @test_throws ArgumentError build([y1; y1], [y2; y2]; designs = X2s)
    twice, _ = build([y1; y1], [y2; y2]; designs = X2s, species = repeat(1:p, 2))
    @test length(twice.leaf_node) == 2p

    @test_throws ArgumentError build(y1, y2[1:end-1])
    @test_throws ArgumentError build(y1, [y2; 0.0])
    @test_throws ArgumentError build(; species = 1:p-1)
    for k in 1:5, rows in (p - 1, p + 1)
        designs = ntuple(j -> j == k ? ones(rows, 1) : X, 5)
        @test_throws ArgumentError build(; designs)
    end
    for bad in ([Inf; y1[2:end]], [-Inf; y1[2:end]])
        @test_throws ArgumentError build(bad, y2)
        @test_throws ArgumentError build(y1, bad)
    end

    # Missing responses and a NaN covariate on the masked row stay accepted.
    Xm = copy(X); Xm[1] = NaN
    ymiss = [NaN; y1[2:end]]
    masked, _ = build(ymiss, y2; designs = (Xm, X, X, X, X))
    @test !masked.obs1[1] && masked.y1[1] == 0.0

    Q = sparse(2.0I, p, p)
    from_q(a, b) = DRModels.make_problem_from_Q(Q, a, b, X, X, X, X, X; group = 1:p)
    @test from_q(ymiss, y2)[1].leaf_node == 1:p
    @test_throws ArgumentError from_q([Inf; y1[2:end]], y2)
end

end
