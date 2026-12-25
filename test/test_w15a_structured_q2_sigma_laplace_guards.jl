module TestW15aStructuredQ2SigmaLaplaceGuards

using Test, DRModels, Random, LinearAlgebra, SparseArrays, StatsModels

const D = DRModels
const NB = D.NegBinomial2()
const GA = D.Gamma()
const WHO = "q2 guard test"

@testset "W15a ordinary and structured q2 / sigma Laplace guards" begin
    @testset "Ordinary q2 parsing preserves labelled and bare routes" begin
        bare = D._ordinary_q2_block((@formula(y ~ x + (1 + x | g))).rhs)
        @test bare !== nothing
        @test bare.group === :g
        @test bare.slope === :x
        @test bare.label === nothing
        labelled = D._ordinary_q2_block((@formula(y ~ x + (1 + x | p | g))).rhs)
        @test labelled !== nothing
        @test labelled.group === :g
        @test labelled.slope === :x
        @test labelled.label === :p
        @test D._ordinary_q2_block(nothing) === nothing
        @test D._ordinary_q2_block((@formula(y ~ x)).rhs) === nothing
        @test D._ordinary_q2_block((@formula(y ~ (1 | g))).rhs) === nothing
        @test D._ordinary_q2_block((@formula(y ~ (0 + x | g))).rhs) === nothing
    end

    @testset "Count mean designs and group-level SD designs" begin
        y = [0.0, 1.0, 2.0]
        X = [1.0 0.0; 1.0 1.0; 1.0 2.0]
        nm = ["(Intercept)", "x"]
        @test D._q2_check_count_design(y, X, nm, WHO) === nothing
        @test D._q2_check_count_design(y, zeros(3, 0), String[], WHO) === nothing
        @test D._q2_check_count_design(y, sparse(X), nm, WHO) === nothing
        @test_throws ArgumentError D._q2_check_count_design(Float64[], zeros(0, 2), nm, WHO)
        @test_throws ArgumentError D._q2_check_count_design(y, X[1:2, :], nm, WHO)
        @test_throws ArgumentError D._q2_check_count_design(y, X, ["x"], WHO)
        @test_throws ArgumentError D._q2_check_count_design(y, ones(3), ["x"], WHO)
        for bad in (NaN, Inf, -Inf)
            Xbad = copy(X)
            Xbad[2, 2] = bad
            @test_throws ArgumentError D._q2_check_count_design(y, Xbad, nm, WHO)
            @test_throws ArgumentError D._q2_check_sd_design(Xbad, nm, 3, WHO)
        end
        @test D._q2_check_sd_design(X, nm, 3, WHO) === nothing
        @test_throws ArgumentError D._q2_check_sd_design(X, nm, 2, WHO)
        @test_throws ArgumentError D._q2_check_sd_design(X, String[], 3, WHO)
        @test_throws ArgumentError D._q2_check_sd_design(Any[1 missing; 1 0], nm, 2, WHO)
        @test D._q2_check_groups([2, 1, 2], 2, 3, WHO) === nothing
        # Unobserved levels can be legitimate for sigma phylogenetic fields.
        @test D._q2_check_groups([1, 3], 3, 2, WHO) === nothing
        for idx in ([0, 1], [-1, 2], [1, 3], [1.0, 2.0], [1], [1, missing])
            @test_throws ArgumentError D._q2_check_groups(idx, 2, 2, WHO)
        end
        @test_throws ArgumentError D._q2_check_groups(Int[], 0, 0, WHO)
    end

    @testset "Covariance shape, symmetry, variances and finite entries" begin
        C = [2.0 0.25; 0.25 1.0]
        @test D._q2_check_kernel(C, 2, WHO) === nothing
        @test D._q2_check_kernel(sparse(C), 2, WHO) === nothing
        @test D._q2_check_kernel(Symmetric(C), 2, WHO) === nothing
        @test D._q2_check_kernel(Diagonal([1.0, 2.0]), 2, WHO) === nothing
        nearly = copy(C)
        nearly[2, 1] += eps(Float64)
        @test D._q2_check_kernel(nearly, 2, WHO) === nothing
        for bad in (zeros(0, 0), ones(2, 3), ones(3, 3), ones(2),
                    [1.0 0.1; 0.7 1.0], [0.0 0.0; 0.0 1.0],
                    [-1.0 0.0; 0.0 1.0], [1.0 Inf; Inf 1.0],
                    [1.0 0.0; NaN 1.0], Any[1 missing; missing 1])
            @test_throws ArgumentError D._q2_check_kernel(bad, 2, WHO)
        end
        @test_throws ArgumentError D._q2_check_kernel(zeros(0, 0), 0, WHO)
        @test D._q2_target_level(:phylo) === :phylogenetic
        @test D._q2_target_level(:spatial) === :spatial
        for kind in (:animal, :relmat, :phylo, :spatial)
            @test D._q2_marker(kind) === getproperty(D, kind)
        end
        @test_throws ArgumentError D._q2_marker(:unsupported)
    end

    @testset "Structured q2 kernel contracts" begin
        labels = ["b", "a", "b", "c"]
        coords = [0.0 0.0; 3.0 0.0; 0.0 4.0]
        kernel(kind, lab = labels; tree = nothing, K = nothing, A = nothing, xy = nothing) =
            D._structured_q2_kernel(kind, :g, lab; tree, K, A, coords = xy, who = WHO)
        C, idx, G = kernel(:spatial; xy = coords)
        @test G == 3
        @test idx == [1, 2, 1, 3]
        @test size(C) == (3, 3)
        @test isposdef(Symmetric(C))
        @test diag(C) ≈ fill(1.0 + 1e-6, 3)
        # Positive distances 3, 4, 5 give the native fixed range 4.
        @test C[1, 2] ≈ exp(-3 / 4)
        @test C[1, 3] ≈ exp(-1.0)
        @test C[2, 3] ≈ exp(-5 / 4)
        @test_throws ArgumentError kernel(:unknown)
        @test_throws ArgumentError kernel(:phylo)
        @test_throws ArgumentError kernel(:phylo; K = ones(3, 3))
        @test_throws ArgumentError kernel(:phylo; xy = coords)
        @test_throws ArgumentError kernel(:spatial)
        @test_throws ArgumentError kernel(:spatial; xy = coords, A = ones(3, 3))
        @test_throws ArgumentError kernel(:spatial; xy = coords, tree = :invalid)
        @test_throws ArgumentError kernel(:spatial, String[]; xy = zeros(0, 2))
        @test_throws ArgumentError kernel(:spatial, ["a", missing]; xy = coords)
        @test_throws ArgumentError kernel(:spatial; xy = zeros(3, 0))
        @test_throws ArgumentError kernel(:spatial; xy = coords[1:2, :])
        for bad in (Inf, -Inf, NaN)
            xy = copy(coords)
            xy[2, 1] = bad
            @test_throws ArgumentError kernel(:spatial; xy)
        end
    end

    @testset "Sigma family response support" begin
        @test D._ss_check_response(NB, [0, 1, 5]) === true
        @test D._ss_check_response(NB, [0.0, 2.0]) === true
        @test D._ss_check_response(GA, [0.125, 1.0, 3.5]) === true
        for fam in (NB, GA)
            for y in (Float64[], [NaN], [Inf], [-Inf], [-1.0], [missing], Any["1"])
                @test_throws ArgumentError D._ss_check_response(fam, y)
            end
        end
        @test_throws ArgumentError D._ss_check_response(NB, [0.5, 1.0])
        @test_throws ArgumentError D._ss_check_response(GA, [0.0, 1.0])
        @test_throws ArgumentError D._ss_check_response(D.Poisson(), [1.0])
    end

    @testset "Sigma kernel routing and raw covariance preservation" begin
        data = (y = [1, 2, 3], x = [0.0, 1.0, -1.0], g = ["b", "a", "b"])
        C = [2.0 0.3; 0.3 0.75]
        ss(kind; d = data, tree = nothing, K = nothing, A = nothing, coords = nothing) =
            D._ss_kernel(kind, :g, d, tree, K, A, coords)
        for (kind, kwargs) in ((:animal, (A = C,)), (:relmat, (K = sparse(C),)))
            mat, idx, G = ss(kind; kwargs...)
            @test mat == C
            @test mat isa Matrix{Float64}
            @test idx == [1, 2, 1]
            @test G == 2
        end
        @test_throws ArgumentError ss(:unknown; A = C)
        @test_throws ArgumentError ss(:animal; d = (y = [1],), A = C)
        @test_throws ArgumentError ss(:animal; d = (g = String[],), A = C)
        @test_throws ArgumentError ss(:animal; d = (g = ["a", missing],), A = C)
        @test_throws ArgumentError ss(:animal)
        @test_throws ArgumentError ss(:relmat)
        @test_throws ArgumentError ss(:phylo)
        @test_throws ArgumentError ss(:spatial)
        @test_throws ArgumentError ss(:animal; A = C, K = C)
        @test_throws ArgumentError ss(:relmat; K = C, A = C)
        @test_throws ArgumentError ss(:relmat; K = C, tree = :bad)
        @test_throws ArgumentError ss(:phylo; K = C)
        @test_throws ArgumentError ss(:spatial; A = C)
        @test_throws ArgumentError ss(:spatial; coords = zeros(2, 0))
        @test_throws ArgumentError ss(:spatial; coords = [0.0 1.0; Inf 1.0])
        for bad in (ones(3, 3), ones(2, 3), ones(2), [1.0 0.1; 0.6 1.0],
                    [1.0 NaN; NaN 1.0], [1.0 0.0; Inf 1.0], [1.0 0.0; 0.0 0.0])
            @test_throws ArgumentError ss(:animal; A = bad)
            @test_throws ArgumentError ss(:relmat; K = bad)
        end
        spatial, idx, G = ss(:spatial; coords = [0.0 0.0; 1.0 0.0])
        @test G == 2
        @test idx == [1, 2, 1]
        @test spatial[1, 2] ≈ exp(-1.0)
        @test isposdef(Symmetric(spatial))
    end

    @testset "Sigma joint layout rejects unsafe indexing" begin
        gs = [[1, 2, 1], [1, 1, 1]]
        loads = [ones(3), [0.5, -0.5, 0.0]]
        Ps = [Matrix{Float64}(I, 2, 2), ones(1, 1)]
        layout(; n = 3, groups = gs, loading = loads, precision = Ps, off = [0, 2], m = 3) =
            D._sf_check_layout(n, groups, loading, precision, off, m)
        @test layout() === nothing
        @test_throws ArgumentError layout(n = 0)
        @test_throws ArgumentError layout(groups = Vector{Int}[])
        @test_throws ArgumentError layout(groups = [[1, 3, 1], gs[2]])
        @test_throws ArgumentError layout(groups = [[1, 0, 1], gs[2]])
        @test_throws ArgumentError layout(groups = [[1, 2], gs[2]])
        @test_throws ArgumentError layout(loading = [ones(3)])
        @test_throws ArgumentError layout(loading = [ones(3), [0.0, Inf, 1.0]])
        @test_throws ArgumentError layout(precision = [Ps[1]])
        @test_throws ArgumentError layout(precision = [ones(2, 1), Ps[2]])
        @test_throws ArgumentError layout(precision = [zeros(0, 0), Ps[2]])
        for offsets in ([0], [1, 2], [0, 1], [0, 3], [0, -1])
            @test_throws ArgumentError layout(off = offsets)
        end
        for m in (0, 1, 2, 4)
            @test_throws ArgumentError layout(; m)
        end
    end

    @testset "Sigma joint density, derivatives and invalid arguments" begin
        rng = Random.Xoshiro(151502)
        gs = [[1, 2, 1], [1, 2, 1]]
        loads = [ones(3), [-0.5, 0.3, 1.0]]
        ds = [fill(0.3, 3), fill(0.2, 3)]
        Ps = [[1.2 -0.1; -0.1 1.1], Matrix{Float64}(I, 2, 2)]
        v0 = 0.1 .* randn(rng, 4)
        joint(v = v0; fam = NB, y = [0.0, 1.0, 3.0], mu = [0.2, -0.1, 0.4],
              eta = fill(-0.4, 3), groups = gs, loading = loads, sd = ds,
              precision = Ps, off = [0, 2], m = 4, deriv = true) =
            D._sf_joint(fam, y, mu, eta, groups, loading, sd, precision, off, m, v; deriv)
        F, g, H = joint()
        @test isfinite(F)
        @test length(g) == 4
        @test size(H) == (4, 4)
        @test all(isfinite, g)
        @test all(isfinite, H)
        @test H ≈ H'
        Fonly, gn, Hn = joint(; deriv = false)
        @test Fonly ≈ F
        @test gn === nothing
        @test Hn === nothing
        h = 1e-5
        for j in eachindex(v0)
            step = zeros(4)
            step[j] = h
            fp, gp, _ = joint(v0 + step)
            fm, gm, _ = joint(v0 - step)
            @test g[j] ≈ (fp - fm) / (2h) atol = 2e-6 rtol = 2e-5
            @test H[:, j] ≈ (gp - gm) / (2h) atol = 2e-5 rtol = 2e-4
        end
        Fg, gg, Hg = joint(; fam = GA, y = [0.5, 1.0, 2.0])
        @test isfinite(Fg) && all(isfinite, gg) && all(isfinite, Hg)
        # Zero SD is the limiting model: the latent gradient/Hessian are the prior's.
        _, gz, Hz = joint(; sd = [zeros(3), zeros(3)])
        P = zeros(4, 4)
        P[1:2, 1:2] = Ps[1]
        P[3:4, 3:4] = Ps[2]
        @test gz ≈ P * v0
        @test Hz ≈ P
        @test_throws ArgumentError joint(zeros(3))
        @test_throws ArgumentError joint([NaN, 0.0, 0.0, 0.0])
        @test_throws ArgumentError joint(; mu = zeros(2))
        @test_throws ArgumentError joint(; eta = zeros(4))
        @test_throws ArgumentError joint(; eta = [0.0, Inf, 0.0])
        @test_throws ArgumentError joint(; y = [1.0, -1.0, 2.0])
        @test_throws ArgumentError joint(; groups = [[1, 3, 1], gs[2]])
        @test_throws ArgumentError joint(; off = [0, 1])
        @test_throws ArgumentError joint(; sd = [ones(3)])
        @test_throws ArgumentError joint(; sd = [ones(2), ones(3)])
        @test_throws ArgumentError joint(; sd = [fill(-0.1, 3), ones(3)])
        @test_throws ArgumentError joint(; sd = [fill(NaN, 3), ones(3)])
        @test_throws ArgumentError joint(; precision = [[1.0 0.0; 0.5 1.0], Ps[2]])
    end
end

end # module TestW15aStructuredQ2SigmaLaplaceGuards
