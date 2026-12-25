module TestFixedPriorsSparsePhyGuardsW14A

using Test
using Random
using LinearAlgebra
using SparseArrays
import DRModels
const D = DRModels

@testset "W14A fixed priors and sparse phylogenetics" begin
    @testset "Fixed prior construction and selectors" begin
        normal = D.drm_prior_normal(dpar=:mu, coef=:x, mean=2, sd=4)
        @test normal isa D.FixedPrior
        @test normal.kind === :normal
        @test normal.coef == "x"
        @test normal.mean == 2.0
        @test normal.precision == 1 / 16
        @test normal.constant ≈ log(4) + log(2π) / 2
        @test normal.df === nothing
        ridge = D.drm_prior_ridge(dpar="mu", coef="all", intercept="exclude", lambda=0)
        @test ridge.intercept === :exclude
        @test ridge.precision == 0
        @test D.FixedPrior(:ridge, :mu, "x", nothing, 0.0, 1.0, 0.0).kind === :ridge
        @test D.FixedPrior(:normal, :mu, "x", nothing, 0, 1, 0, nothing).precision == 1.0
        for x in (NaN, Inf, -Inf, 0.0, -1.0, true, missing, "1")
            @test_throws ArgumentError D.drm_prior_normal(dpar=:mu, coef=:x, sd=x)
            @test_throws ArgumentError D.drm_prior_student_t(dpar=:mu, coef=:x, scale=x, df=4)
            @test_throws ArgumentError D.drm_prior_student_t(dpar=:mu, coef=:x, scale=2, df=x)
        end
        for x in (NaN, Inf, -Inf, missing, nothing, true, "bad")
            @test_throws ArgumentError D.drm_prior_normal(dpar=:mu, coef=:x, mean=x, sd=1)
            @test_throws ArgumentError D.drm_prior_student_t(dpar=:mu, coef=:x, location=x, scale=1, df=4)
            @test_throws ArgumentError D.drm_prior_ridge(dpar=:mu, coef=:x, lambda=x)
        end
        for x in ("", "  ", "x\0y", nothing, missing, 1)
            @test_throws ArgumentError D.drm_prior_normal(dpar=x, coef=:x, sd=1)
            @test_throws ArgumentError D.drm_prior_normal(dpar=:mu, coef=x, sd=1)
        end
        @test_throws ArgumentError D.drm_prior_ridge(dpar=:mu, coef=:x, lambda=-1)
        @test_throws ArgumentError D.drm_prior_ridge(dpar=:mu, coef="all", lambda=1)
        @test_throws ArgumentError D.drm_prior_ridge(dpar=:mu, coef="all", intercept=:bad, lambda=1)
        @test_throws ArgumentError D.drm_prior_ridge(dpar=:mu, coef=:x, intercept=:include, lambda=1)
        @test_throws ArgumentError D.drm_prior_normal(dpar=:mu, coef=:x, sd=1e300)
        @test_throws ArgumentError D.drm_prior_normal(dpar=:mu, coef=:x, sd=1e-300)
        @test_throws ArgumentError D.FixedPrior(:bad, :mu, "x", nothing, 0, 1, 0, nothing)
        @test_throws ArgumentError D.FixedPrior(:normal, :mu, "x", nothing, 0, 0, 0, nothing)
        @test_throws ArgumentError D.FixedPrior(:ridge, :mu, "x", nothing, 0, 1, Inf, nothing)
        @test_throws ArgumentError D.FixedPrior(:student_t, :mu, "x", nothing, 0, 1, 0, nothing)
        @test_throws ArgumentError D.FixedPrior(:normal, :mu, "x", nothing, 0, 1, 0, 3)
        @test_throws ArgumentError D.FixedPrior(:ridge, :mu, "all", nothing, 0, 1, 0, nothing)
    end

    @testset "Gamma prior construction and representability" begin
        sd = D.drm_prior_sd_gamma(group=:site, shape=3, rate=2)
        residual = D.drm_prior_residual_sd_gamma(shape=3, rate=2)
        @test sd isa D.SDGammaPrior
        @test sd.group == "site"
        @test sd.dpar === :mu
        @test sd.coef == "(Intercept)"
        @test residual isa D.ResidualSDGammaPrior
        @test residual.mean == 1.5
        @test D._residual_sd_gamma_prior(1.5, 3).rate == 2.0
        @test D.SDGammaPrior(:mu, "site", "(Intercept)", 3, 2).rate === 2.0
        @test D.ResidualSDGammaPrior(1.5, 3, 2).shape === 3.0
        for x in (NaN, Inf, -Inf, -1, 0, 1, true, missing, nothing, "2")
            @test_throws ArgumentError D.drm_prior_sd_gamma(group=:site, shape=x, rate=2)
            @test_throws ArgumentError D.drm_prior_residual_sd_gamma(shape=x, rate=2)
            @test_throws ArgumentError D._residual_sd_gamma_prior(2, x)
            @test_throws ArgumentError D.SDGammaPrior(:mu, "site", "(Intercept)", x, 2)
            @test_throws ArgumentError D.ResidualSDGammaPrior(1, x, 2)
        end
        for x in (NaN, Inf, -Inf, -1, 0, true, missing, nothing, "2")
            @test_throws ArgumentError D.drm_prior_sd_gamma(group=:site, shape=2, rate=x)
            @test_throws ArgumentError D.drm_prior_residual_sd_gamma(shape=2, rate=x)
            @test_throws ArgumentError D._residual_sd_gamma_prior(x, 2)
            @test_throws ArgumentError D.SDGammaPrior(:mu, "site", "(Intercept)", 2, x)
            @test_throws ArgumentError D.ResidualSDGammaPrior(x, 2, 1)
            @test_throws ArgumentError D.ResidualSDGammaPrior(1, 2, x)
        end
        for x in ("", "   ", "site\0x", nothing, missing, 1)
            @test_throws ArgumentError D.drm_prior_sd_gamma(group=x, shape=2, rate=1)
            @test_throws ArgumentError D.SDGammaPrior(:mu, x, "(Intercept)", 2, 1)
        end
        for x in (:sigma, :other, nothing, missing)
            @test_throws ArgumentError D.drm_prior_sd_gamma(dpar=x, group=:g, shape=2, rate=1)
        end
        for x in (:mu, :other, nothing, missing)
            @test_throws ArgumentError D.drm_prior_residual_sd_gamma(dpar=x, shape=2, rate=1)
        end
        for x in ("x", "all", "", missing, nothing)
            @test_throws ArgumentError D.drm_prior_sd_gamma(group=:g, coef=x, shape=2, rate=1)
            @test_throws ArgumentError D.drm_prior_residual_sd_gamma(coef=x, shape=2, rate=1)
        end
        @test_throws ArgumentError D.drm_prior_residual_sd_gamma(shape=2, rate=nextfloat(0.0))
        @test_throws ArgumentError D._residual_sd_gamma_prior(nextfloat(0.0), 2)
        @test_throws ArgumentError D.drm_prior_sd_gamma(group=:g, shape=big"1e400", rate=1)
        @test_throws ArgumentError D.drm_prior_residual_sd_gamma(shape=2, rate=big"1e-400")
    end

    @testset "Fixed selection, offsets, penalties and gradients" begin
        names = [:mu => ["(Intercept)", "x", "z"], :sigma => ["(Intercept)"]]
        ints = Dict(:mu => 1, :sigma => 1)
        p = D.drm_prior_normal(dpar=:mu, coef="all", intercept=:exclude, mean=1, sd=2)
        s = D.drm_prior_ridge(dpar=:sigma, coef="(Intercept)", lambda=3)
        rows = D._resolve_fixed_priors(D.drm_priors(p, s), names, ints)
        @test getproperty.(rows, :index) == [2, 3, 4]
        @test getproperty.(rows, :matrix_column) == [2, 3, 1]
        @test getproperty.(rows, :coef) == ["x", "z", "(Intercept)"]
        @test rows[1].reason === :all
        @test rows[3].reason === :exact
        @test rows[1].sd == 2.0
        θ = [0.0, 3.0, -1.0, 2.0]
        @test D._fixed_prior_value(rows, θ) ≈ 2p.constant + 7
        @test D._prior_gradient(rows[1], θ) ≈ 0.5
        @test D._prior_gradient(rows[3], θ) ≈ 6.0
        @test D._fixed_prior_value(NamedTuple[], Float32[]) === 0.0f0
        @test isempty(D._resolve_fixed_priors(D.FixedPrior[], names, ints))
        @test_throws ArgumentError D._resolve_fixed_priors([p, p], names, ints)
        @test_throws ArgumentError D._resolve_fixed_priors([p], names, Dict(:mu => 0))
        @test_throws ArgumentError D._resolve_fixed_priors([p], names, Dict(:mu => 4))
        @test_throws ArgumentError D._resolve_fixed_priors([p], [names[1], names[1]], ints)
        unknown = D.drm_prior_ridge(dpar=:other, coef=:x, lambda=1)
        absent = D.drm_prior_ridge(dpar=:mu, coef=:absent, lambda=1)
        exact = D.drm_prior_ridge(dpar=:mu, coef=:x, lambda=1)
        @test_throws ArgumentError D._resolve_fixed_priors([unknown], names, ints)
        @test_throws ArgumentError D._resolve_fixed_priors([absent], names, ints)
        @test_throws ArgumentError D._resolve_fixed_priors([exact], [:mu => ["x", "x"]], Dict())
        @test_throws ArgumentError D._resolve_fixed_priors([p, exact], names, ints)
        @test_throws ArgumentError D._fixed_prior_value(rows, zeros(3))
        @test_throws ArgumentError D._fixed_prior_value(rows, zeros(2, 2))
        @test_throws ArgumentError D._prior_gradient(rows[3], zeros(3))
        for x in (NaN, Inf, -Inf)
            @test_throws ArgumentError D._fixed_prior_value(rows, [0.0, x, 0.0, 0.0])
            @test_throws ArgumentError D._prior_gradient(rows[1], [0.0, x])
        end
        zero_ridge = D.drm_prior_ridge(dpar=:mu, coef=:x, lambda=0)
        zr = D._resolve_fixed_priors([zero_ridge], names, ints)
        @test D._fixed_prior_value(zr, [0.0, floatmax(Float64)]) == 0.0
        @test D._prior_gradient(only(zr), [0.0, floatmax(Float64)]) == 0.0
        @test isinf(only(zr).sd)
        t = D.drm_prior_student_t(dpar=:mu, coef=:x, location=1, scale=2, df=5)
        tr = only(D._resolve_fixed_priors([t], names, ints))
        @test tr.df == 5
        @test tr.scale_parameter == 2
        @test D._fixed_prior_value([tr], [0.0, 1.0]) ≈ t.constant
        @test D._fixed_prior_value([tr], [0.0, 3.0]) ≈ t.constant + 3log1p(1 / 5)
        @test D._prior_gradient(tr, [0.0, 3.0]) ≈ 0.5
        @test_throws ArgumentError D._fixed_prior_value([merge(tr, (df=0.0,))], θ)
        @test_throws ArgumentError D._fixed_prior_value([merge(tr, (index=0,))], θ)
        @test_throws ArgumentError D._fixed_prior_value([merge(tr, (precision=NaN,))], θ)
    end

    @testset "SD prior resolution and natural-scale density" begin
        a = D.drm_prior_sd_gamma(group=:a, shape=3, rate=2)
        b = D.drm_prior_sd_gamma(group=:b, shape=2, rate=1)
        r = D.drm_prior_residual_sd_gamma(shape=2, rate=1)
        @test D._resolve_sd_prior([r], nothing, 0) === nothing
        @test isempty(D._resolve_sd_priors([r], Symbol[], 1))
        rows = D._resolve_sd_priors(D.drm_priors(b, a, r), [:a, :b], 4)
        @test getproperty.(rows, :index) == [5, 4]
        @test getproperty.(rows, :group) == ["b", "a"]
        @test all(x -> x.class === :random_effect_sd && x.scale === :sd, rows)
        @test D._sd_prior_value(rows[1], zeros(5)) ≈ 1.0
        @test D._sd_prior_value(rows[2], zeros(5)) ≈ 2 - 2log(2)
        @test_throws ArgumentError D._resolve_sd_prior([a, a], :a, 1)
        @test_throws ArgumentError D._resolve_sd_prior([a], :b, 1)
        @test_throws ArgumentError D._resolve_sd_prior([a], :a, 0)
        @test_throws ArgumentError D._resolve_sd_prior([a], :a, true)
        @test_throws ArgumentError D._resolve_sd_priors([a], [:a, :a], 1)
        @test_throws ArgumentError D._resolve_sd_priors([a], Any[:a, "a"], 1)
        @test_throws ArgumentError D._resolve_sd_priors([a, a], [:a], 1)
        @test_throws ArgumentError D._resolve_sd_priors([b], [:a], 1)
        @test_throws ArgumentError D._resolve_sd_priors([b], [:a, :b], typemax(Int))
        @test_throws ArgumentError D._sd_prior_value(rows[1], zeros(4))
        @test_throws ArgumentError D._sd_prior_value(merge(rows[1], (rate=0.0,)), zeros(5))
        @test_throws ArgumentError D._sd_prior_value(merge(rows[1], (shape=NaN,)), zeros(5))
        @test_throws ArgumentError D._sd_prior_value(rows[1], fill(Inf, 5))
        names = [:mu => ["(Intercept)", "x"], :sigma => ["(Intercept)"]]
        rr = only(D._resolve_residual_sd_priors([r], names, Dict(:sigma => 1)))
        @test rr.index == 3
        @test rr.kind === :residual_sd_gamma
        @test rr.class === :residual_sd
        @test D._fixed_prior_value([rr], zeros(3)) ≈ 1.0
        @test D._fixed_prior_value([rr], [0.0, 0.0, log(2)]) ≈ 2 - log(2)
        @test D._prior_gradient(rr, [0.0, 0.0, log(2)]) ≈ 1.0
        @test D._resolve_residual_sd_prior([a], names) === nothing
        @test_throws ArgumentError D._resolve_residual_sd_prior([r, r], names)
        @test_throws ArgumentError D._resolve_residual_sd_prior([r], [:mu => ["x"]])
        @test_throws ArgumentError D._resolve_residual_sd_prior([r], [:sigma => ["(Intercept)", "x"]])
        @test_throws ArgumentError D._resolve_residual_sd_prior([r], [names[2], names[2]])
        @test_throws ArgumentError D._resolve_residual_sd_priors([r], names, Dict())
        @test_throws ArgumentError D._resolve_residual_sd_priors([r], names, Dict(:sigma => true))
    end

    @testset "Newick tokenization and malformed input" begin
        for text in ("", "   \n", ";", "();", "(A:1);", "(A:1,B:1", "(A:1,B:1)",
                     "(A:1,B:1));", "((A:1,B:1);", "(,B:1);", "(A:1,);", "(A:1,,B:1);",
                     "(:1,B:1);", "('':1,B:1);", "(A:1,A:2);", "('A':1,A:2);",
                     "(A,B:1);", "(A:0,B:1);", "(A:-1,B:1);", "(A:Inf,B:1);",
                     "(A:NaN,B:1);", "(A:1e999,B:1);", "(A:1e,B:1);", "(A:.,B:1);",
                     "(A:1.2.3,B:1);", "(A:--1,B:1);", "(A:,B:1);", "(A:1,B:1):-1;",
                     "(A:1,B:1):NaN;", "(A:1,B:1):1e999;", "(A:1,B:1);junk", "A;;",
                     "(A:1,B:1);(C:1,D:1);", "(A B:1,C:1);", "('A:1,B:1);",
                     "(A[comment]:1,B:1);", "(A\0:1,B:1);", "((A:1,B:1),C:1);",
                     "((A:1,B:1):-1,C:1);", "(A:1e-320,B:1);" )
            @test_throws ArgumentError D.augmented_phy(text)
        end
        tree = D.augmented_phy(" \n ( 'α β' : 1e-1, 'O''Brien':2E-1, 'x,y':.3 ) root :0 ; \t")
        @test tree.leaf_names == ["α β", "O'Brien", "x,y"]
        @test tree.branch_lengths ≈ [0.1, 0.2, 0.3]
        @test tree.leaf_indices == [1, 2, 3]
        @test tree.n_total == 4
        @test tree.root_index == 4
        @test D.augmented_phy("(A:1,B:1):5;").Q_topology == D.augmented_phy("(A:1,B:1);").Q_topology
        @test D.augmented_phy("(' a ':1,'b;c':1);").leaf_names == [" a ", "b;c"]
    end

    @testset "Sparse assembly, dimensions and indexing" begin
        edges = [(4, 1, 1.0), (4, 2, 2.0), (5, 4, 3.0), (5, 3, 4.0)]
        phy = D.make_phy(edges, 3; leaf_names=["A", "B", "C"])
        parsed = D.augmented_phy("((A:1,B:2):3,C:4);")
        @test phy isa D.AugmentedPhy{Float64}
        @test phy.Q_topology == parsed.Q_topology
        @test phy.branch_lengths == parsed.branch_lengths
        @test phy.leaf_names == parsed.leaf_names
        @test phy.n_leaves == 3
        @test phy.n_total == 5
        @test phy.root_index == 5
        @test issparse(phy.Q_topology)
        @test issymmetric(phy.Q_topology)
        @test nnz(phy.Q_topology) == 3phy.n_total - 2
        @test norm(phy.Q_topology * ones(5), Inf) < 1e-14
        @test D._phylo_tip_depths(phy) ≈ [4, 5, 4]
        @test D.phylo_tree_height(phy) ≈ 5
        @test !D._phylo_tree_is_ultrametric(phy)
        Q, pos, q = D.augmented_tree_precision(phy)
        @test q == 4
        @test pos == [1, 2, 3]
        @test Q == phy.Q_topology[1:4, 1:4]
        @test isposdef(Symmetric(Matrix(Q)))
        expected = [4.0 3.0 0.0; 3.0 5.0 0.0; 0.0 0.0 4.0]
        @test D.sigma_phy_dense(phy) ≈ expected
        @test D.sigma_phy_dense(phy; σ²_phy=2) ≈ 2expected
        @test D.sigma_phy_dense(phy; σ²_phy=0) == zeros(3, 3)
        for v in (-1.0, Inf, -Inf, NaN, true)
            @test_throws ArgumentError D.sigma_phy_dense(phy; σ²_phy=v)
        end
        rng = Random.Xoshiro(20261225)
        z = randn(rng, 5)
        @test dot(z, phy.Q_topology * z) ≈ sum((z[i] - z[j])^2 / b for (i, j, b) in edges)
        nonlast = D.make_phy([(4, 5, 3.0), (5, 1, 1.0), (5, 2, 2.0), (4, 3, 4.0)], 3; root_index=4)
        @test D.sigma_phy_dense(nonlast) ≈ expected
        @test D.augmented_tree_precision(nonlast)[2] == [1, 2, 3]
        @test_throws ArgumentError D.make_phy(edges, 3; root_index=4)
        @test_throws ArgumentError D.make_phy(edges, 3; leaf_names=["A", "B"])
        @test_throws ArgumentError D.make_phy(edges, 3; leaf_names=["A", "A", "C"])
        @test_throws ArgumentError D.make_phy(edges, 3; leaf_names=["A", "", "C"])
        @test_throws ArgumentError D.make_phy([(3, 1, 1), (3, 2, 1), (3, 2, 2)], 2)
        @test_throws ArgumentError D.make_phy([(3, 1, 1), (1000000000, 2, 1)], 2)
        @test_throws ArgumentError D.make_phy([(3, 1, 1), (3, 2, true)], 2)
        @test_throws ArgumentError D.make_phy([(3, 1, 1), (3, 2, Inf)], 2)
        @test_throws ArgumentError D.make_phy([(3, 1, 1), (3, 2, 0)], 2)
        @test_throws ArgumentError D.make_phy([(3, 1, 1), (2, 3, 1)], 2)
        @test_throws ArgumentError D.make_phy([(3, 1, 1), (4, 2, 1)], 2)
        @test_throws ArgumentError D._phy_topology_precision([(3, 0, 1.0)], 3)
        @test_throws ArgumentError D._phy_topology_precision([(4, 1, 1.0)], 3)
        @test_throws ArgumentError D._phy_topology_precision([(1, 1, 1.0)], 3)
        @test_throws ArgumentError D._phy_topology_precision([(1, 2)], 3)
        @test_throws ArgumentError D._phy_topology_precision([(true, 2, 1.0)], 3)
        @test_throws ArgumentError D._phy_topology_precision(Tuple[], 0)
        @test_throws ArgumentError D._phy_topology_precision([(3, 1, 1e-308), (3, 2, 1e-308)], 3)
    end

    @testset "AugmentedPhy direct construction and mutable arrays" begin
        base = D.augmented_phy("(A:1,B:2);")
        Q = base.Q_topology
        build(; p=2, n=3, matrix=Q, idx=[1, 2], names=["A", "B"], lengths=[1.0, 2.0], root=3) =
            D.AugmentedPhy{Float64}(p, n, matrix, idx, names, lengths, root)
        @test build().Q_topology == Q
        @test D.AugmentedPhy(2, 3, Q, [1, 2], ["A", "B"], [1.0, 2.0], 3) isa D.AugmentedPhy{Float64}
        @test_throws ArgumentError build(p=0)
        @test_throws ArgumentError build(p=4)
        @test_throws ArgumentError build(n=0)
        @test_throws ArgumentError build(matrix=spzeros(2, 3))
        @test_throws ArgumentError build(matrix=spzeros(4, 4))
        @test_throws ArgumentError build(idx=[1])
        @test_throws ArgumentError build(idx=[1, 1])
        @test_throws ArgumentError build(idx=[0, 2])
        @test_throws ArgumentError build(idx=[1, 4])
        @test_throws ArgumentError build(idx=[1, 3])
        @test_throws ArgumentError build(names=["A"])
        @test_throws ArgumentError build(names=["A", "A"])
        @test_throws ArgumentError build(lengths=[1.0])
        @test_throws ArgumentError build(lengths=[1.0, Inf])
        @test_throws ArgumentError build(lengths=[1.0, 0.0])
        @test_throws ArgumentError build(root=0)
        @test_throws ArgumentError build(root=4)
        @test_throws ArgumentError build(root=1)
        bad = copy(Q); bad[1, 1] = NaN
        @test_throws ArgumentError build(matrix=bad)
        asymmetric = copy(Q); asymmetric[1, 3] = -2.0
        @test_throws ArgumentError build(matrix=asymmetric)
        altered = build(matrix=copy(Q))
        altered.leaf_indices[1] = 0
        @test_throws ArgumentError D.augmented_tree_precision(altered)
        @test_throws ArgumentError D.phylo_tree_height(altered)
        altered = build(matrix=copy(Q))
        pop!(altered.leaf_indices)
        @test_throws ArgumentError D.sigma_phy_dense(altered)
        altered = build(matrix=copy(Q))
        altered.Q_topology[1, 1] = Inf
        @test_throws ArgumentError D.augmented_tree_precision(altered)
        @test_throws ArgumentError D._phylo_tip_depths(altered)
        disconnected = build(matrix=copy(Q))
        disconnected.Q_topology[1, 3] = 0.0
        disconnected.Q_topology[3, 1] = 0.0
        @test_throws ArgumentError D.phylo_tree_height(disconnected)
    end

    @testset "Tree generators and correlation scaling" begin
        for generate in (D.random_balanced_tree, D.random_caterpillar_tree)
            for p in (2, 3, 5, 8)
                phy = generate(p; branch_length=0.25)
                @test phy.n_leaves == p
                @test phy.n_total == 2p - 1
                @test length(phy.branch_lengths) == 2p - 2
                @test all(==(0.25), phy.branch_lengths)
                @test D.phylo_tree_height(phy) ≈ maximum(diag(D.sigma_phy_dense(phy)))
            end
            for p in (0, -1, true)
                @test_throws ArgumentError generate(p)
            end
            for b in (0.0, -1.0, Inf, NaN, true, nextfloat(0.0))
                @test_throws ArgumentError generate(3; branch_length=b)
            end
        end
        singleton = D.random_caterpillar_tree(1; branch_length=0.5)
        @test singleton.n_total == singleton.n_leaves == 1
        @test singleton.root_index == 1
        @test singleton.branch_lengths == [0.5]
        @test D.phylo_tree_height(singleton) == 0.0
        @test_throws ArgumentError D.augmented_tree_precision(singleton)
        @test_throws ArgumentError D.sigma_phy_dense(singleton)
        @test_throws ArgumentError D.random_balanced_tree(1)
        @test_throws ArgumentError D.random_caterpillar_tree(1; branch_length=nextfloat(0.0))
        tip = D.augmented_phy("A;")
        @test tip.n_total == 1
        @test isempty(tip.branch_lengths)
        @test D.phylo_tree_height(tip) == 0.0
        u = D.random_balanced_tree(4; branch_length=1.5)
        @test D._phylo_tree_is_ultrametric(u)
        @test D.phylo_tree_height(u) ≈ 3.0
        scaled, mode = D._phylo_mean_correlation_tree(u)
        @test mode === :correlation
        @test D.phylo_tree_height(scaled) ≈ 1.0
        @test D.sigma_phy_dense(scaled) ≈ D.sigma_phy_dense(u) / 3
        @test scaled.leaf_names == u.leaf_names
        @test scaled.branch_lengths ≈ u.branch_lengths ./ 3
        @test first(D._phylo_mean_correlation_tree(scaled)) === scaled
        uneven = D.augmented_phy("(A:1,B:2);")
        unchanged, mode = D._phylo_mean_correlation_tree(uneven)
        @test unchanged === uneven
        @test mode === :covariance
    end
end

end # module TestFixedPriorsSparsePhyGuardsW14A
