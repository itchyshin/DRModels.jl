module TestW21BSparsePhyValidation

using Test
using DRModels: random_balanced_tree, random_caterpillar_tree, sigma_phy_dense,
                phylo_tree_height, augmented_tree_precision, augmented_phy, make_phy

@testset "Sparse phylogeny input validation" begin
    for build in (random_balanced_tree, random_caterpillar_tree)
        @testset "$build" begin
            for p in (false, true, 0, -1)
                @test_throws ArgumentError build(p)
            end
            for p in (1, 2, 5), b in (false, true, 0.0, -0.5, NaN, Inf, -Inf, nextfloat(0.0))
                @test_throws ArgumentError build(p; branch_length = b)
            end

            single = build(1; branch_length = 1//4)
            @test single.n_leaves == single.n_total == single.root_index == 1
            @test single.leaf_indices == [1]
            @test single.leaf_names == ["L1"]
            @test single.branch_lengths == [0.25]
            @test Matrix(single.Q_topology) == fill(4.0, 1, 1)
            @test phylo_tree_height(single) == 0.0
            @test sigma_phy_dense(single) == zeros(1, 1)

            pair = build(2; branch_length = 2)
            Q, positions, q = augmented_tree_precision(pair)
            @test q == 2
            @test positions == [1, 2]
            @test Matrix(Q) == [0.5 0; 0 0.5]
            @test phylo_tree_height(pair) == 2.0
            @test sigma_phy_dense(pair; σ²_phy = 3) == [6.0 0; 0 6.0]

            for phy in (single, pair)
                for v in (false, true, -1, -0.01, NaN, Inf, -Inf)
                    @test_throws ArgumentError sigma_phy_dense(phy; σ²_phy = v)
                end
                @test sigma_phy_dense(phy; σ²_phy = 0.0) == zeros(phy.n_leaves, phy.n_leaves)
            end
        end
    end
end

@testset "Shared root-to-tip paths determine covariance" begin
    edges = [(4, 1, 0.5), (4, 2, 0.5), (5, 4, 0.5), (5, 3, 0.5)]
    expected = [1.0 0.5 0; 0.5 1.0 0; 0 0 0.5]
    for phy in (make_phy(edges, 3; root_index = 5),
                augmented_phy("((L1:0.5,L2:0.5):0.5,L3:0.5);"),
                random_balanced_tree(3; branch_length = 0.5),
                random_caterpillar_tree(3; branch_length = 0.5))
        @test phylo_tree_height(phy) == 1.0
        @test sigma_phy_dense(phy) ≈ expected
        @test sigma_phy_dense(phy; σ²_phy = 0.25) ≈ 0.25 .* expected
    end

    balanced = random_balanced_tree(4; branch_length = 1)
    ladder = random_caterpillar_tree(4; branch_length = 1)
    @test phylo_tree_height(balanced) == 2.0
    @test phylo_tree_height(ladder) == 3.0
    @test sigma_phy_dense(balanced) ≈ [2 1 0 0; 1 2 0 0; 0 0 2 1; 0 0 1 2]
    @test sigma_phy_dense(ladder) ≈ [3 2 1 0; 2 3 1 0; 1 1 2 0; 0 0 0 1]
end

end # module
