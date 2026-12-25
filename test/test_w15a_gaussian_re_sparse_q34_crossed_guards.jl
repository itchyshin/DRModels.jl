module TestW15aGaussianReSparseQ34CrossedGuards

using Test, DRModels, Random, LinearAlgebra, SparseArrays, StatsModels

const D = DRModels

@testset "W15a Gaussian sparse and correlated SD guards" begin
    rng = Random.Xoshiro(150341)

    @testset "Sparse component construction" begin
        n = 6
        gi = [1, 2, 1, 2, 1, 2]
        gj = [1, 1, 2, 2, 3, 3]
        w = randn(rng, n)
        des = D._multi_re_design([(ones(n), gi, 2, :g), (w, gj, 3, :h)], n)
        @test size(des.Z) == (n, 5)
        @test des.offs == [0, 2, 5]
        @test des.colcomp == [1, 1, 2, 2, 2]
        @test des.cols[:, 1] == gi
        @test des.cols[:, 2] == gj .+ 2
        @test des.wts[:, 2] == w
        @test all(==(1.0), nonzeros(des.Mpat))
        @test Matrix(des.Z) * ones(5) ≈ ones(n) + w
        @test_throws ArgumentError D._multi_re_design([], -1)
        @test_throws ArgumentError D._multi_re_design([(w, gi, 2)], n)
        @test_throws ArgumentError D._multi_re_design([(w, gi, 0, :g)], n)
        @test_throws ArgumentError D._multi_re_design([(w, gi, -2, :g)], n)
        @test_throws DimensionMismatch D._multi_re_design([(w[1:5], gi, 2, :g)], n)
        @test_throws DimensionMismatch D._multi_re_design([(w, gi[1:5], 2, :g)], n)
        for bad in (0, -1, 3)
            idx = copy(gi); idx[2] = bad
            @test_throws ArgumentError D._multi_re_design([(w, idx, 2, :g)], n)
        end
        @test_throws ArgumentError D._multi_re_design([(w, Float64.(gi), 2, :g)], n)
        for bad in (NaN, Inf, -Inf)
            ww = copy(w); ww[3] = bad
            @test_throws ArgumentError D._multi_re_design([(ww, gi, 2, :g)], n)
        end
        # Empty components, unused levels and zero loadings are not invalid indices.
        emptydes = D._multi_re_design([], n)
        @test size(emptydes.Z) == (n, 0)
        @test emptydes.offs == [0]
        zero = D._multi_re_design([(zeros(n), gi, 3, :g)], n)
        @test size(zero.Z) == (n, 3)
        @test iszero(Matrix(zero.Z))
    end

    @testset "Sparse factor input and whitening overflow" begin
        Z = sparse([1.0 0.0; 0.0 1.0; 1.0 0.0])
        s = ones(3); r = [0.2, -0.7, 0.4]
        for f in (D._multi_re_factor, D._multi_re_sparse_qr)
            @test_throws DimensionMismatch f(Z, ones(2), r)
            @test_throws DimensionMismatch f(Z, s, ones(4))
            @test_throws ArgumentError f(Z, [-1.0, 1.0, 1.0], r)
            for bad in (NaN, Inf, -Inf)
                @test_throws ArgumentError f(Z, [1.0, bad, 1.0], r)
                @test_throws ArgumentError f(Z, s, [bad, 0.0, 1.0])
                Zbad = copy(Z); nonzeros(Zbad)[1] = bad
                @test_throws ArgumentError f(Zbad, s, r)
            end
        end
        @test_throws ArgumentError D._multi_re_sparse_qr(Z, fill(floatmax(Float64), 3), fill(2.0, 3))
        @test_throws ArgumentError D._multi_re_sparse_qr(2.0 .* Z, fill(floatmax(Float64), 3), r)
        F0 = D._multi_re_factor(Z, zeros(3), r)
        @test F0.bhat == zeros(2)
        @test F0.logdetM == 0.0
        @test D._multi_re_factor(Z, fill(1e4, 3), r).route === :qr
        Z0 = spzeros(Float64, 3, 0)
        for allow in (true, false)
            F = D._multi_re_factor(Z0, s, r; allow_chol = allow)
            @test isempty(F.bhat) && isempty(F.perm)
            @test F.logdetM === 0.0
            S = D._multi_re_selinv(F, spzeros(Float64, 0, 0))
            @test isempty(D._selinv_diag(S, 0))
            @test D._multi_re_leverage(S, D._multi_re_design([], 3), Float64[]) == zeros(3)
        end
    end

    @testset "Sparse QR/Cholesky equivalence and inverse pattern" begin
        n = 12
        gi = repeat(1:3, 4); gj = repeat(1:4, inner = 3)
        w = randn(rng, n)
        des = D._multi_re_design([(ones(n), gi, 3, :g), (w, gj, 4, :h)], n)
        sd = [0.6, 1.2]
        Z = des.Z * Diagonal(sd[des.colcomp])
        s = 0.5 .+ rand(rng, n); r = randn(rng, n)
        M = Matrix(I, 7, 7) + Matrix(Z)' * Diagonal(s .^ 2) * Matrix(Z)
        Minv = inv(M)
        expected = M \ (Z' * ((s .^ 2) .* r))
        for allow in (true, false)
            F = D._multi_re_factor(Z, s, r; allow_chol = allow)
            @test F.route === (allow ? :cholesky : :qr)
            @test F.bhat ≈ expected rtol = 1e-10 atol = 1e-12
            @test F.logdetM ≈ logdet(Symmetric(M)) rtol = 1e-10
            @test Matrix(F.L * F.L') ≈ M[F.perm, F.perm] rtol = 1e-10
            S = D._multi_re_selinv(F, des.Mpat)
            @test D._selinv_diag(S, 7) ≈ diag(Minv) rtol = 1e-10
            @test D._multi_re_leverage(S, des, sd) ≈ diag(Matrix(Z) * Minv * Matrix(Z)') rtol = 1e-10
            @test D._multi_re_leverage(S, des, zeros(2)) == zeros(n)
            @test_throws DimensionMismatch D._multi_re_leverage(S, des, [1.0])
            for bad in (-0.1, NaN, Inf)
                @test_throws ArgumentError D._multi_re_leverage(S, des, [1.0, bad])
            end
            @test_throws DimensionMismatch D._multi_re_selinv(F, spzeros(Float64, 6, 6))
            badperm = D._MultiREFactor(F.L, ones(Int, 7), F.bhat, F.logdetM, F.route)
            @test_throws ArgumentError D._multi_re_selinv(badperm, des.Mpat)
        end
        cache = Ref{Any}(nothing)
        theta = [0.2, -0.3]
        F = D._multi_re_cached_factor!(cache, theta, Z, s, r)
        @test D._multi_re_cached_factor!(cache, copy(theta), Z, s, r) === F
        theta[1] += 1
        @test cache[][1] != theta
    end

    @testset "Malformed lower factors and singular pivots" begin
        P = sparse(1.0I, 2, 2)
        @test_throws DimensionMismatch D._closed_lower_factor(spzeros(Float64, 3, 2), P)
        @test_throws DimensionMismatch D._closed_lower_factor(P, spzeros(Float64, 1, 1))
        @test_throws ErrorException D._closed_lower_factor(spzeros(Float64, 2, 2), P)
        @test_throws ErrorException D._closed_lower_factor(sparse([1.0 1.0; 0.0 1.0]), P)
        L = copy(P); nonzeros(L)[2] = 0.0
        @test_throws SingularException D._closed_lower_factor(L, P)
        L = copy(P); nonzeros(L)[1] = Inf
        @test_throws ArgumentError D._closed_lower_factor(L, P)
        cp, rv, v = D._closed_lower_factor(sparse([-2.0 0.0; 1.0 -3.0]), P)
        @test cp == [1, 3, 4]
        @test rv == [1, 2, 2]
        @test v == [2.0, -1.0, 3.0]
        @test D._closed_lower_factor(spzeros(Float64, 0, 0), spzeros(Float64, 0, 0)) == ([1], Int[], Float64[])
    end

    @testset "Central-difference Hessian" begin
        A = [3.0 0.4; 0.4 2.0]
        grad! = (g, x) -> mul!(g, A, x)
        H = D._multi_re_fd_hessian(grad!, [0.0, -3.0])
        @test H ≈ A atol = 1e-9
        @test issymmetric(H)
        @test size(D._multi_re_fd_hessian(grad!, Float64[])) == (0, 0)
        for bad in (Inf, -Inf, NaN, floatmax(Float64))
            @test_throws ArgumentError D._multi_re_fd_hessian(grad!, [bad, 0.0])
        end
        @test_throws ErrorException D._multi_re_fd_hessian((g, x) -> fill!(g, NaN), [0.0])
    end

    @testset "TMB row-major correlation map and overflow-safe normalization" begin
        @test D._q34_corr_from_theta(Float64[]) == ones(1, 1)
        @test_throws ArgumentError D._q34_corr_chol(Float64[], 0)
        @test_throws ArgumentError D._q34_corr_chol(Float64[], -2)
        @test_throws DimensionMismatch D._q34_corr_chol([0.1], typemax(Int))
        for q in 2:4
            np = q * (q - 1) ÷ 2
            theta = randn(rng, np)
            raw = Matrix{Float64}(I, q, q)
            k = 0
            for i in 1:q, j in 1:(i-1)
                k += 1
                raw[i, j] = theta[k]
            end
            ref = raw ./ sqrt.(sum(abs2, raw; dims = 2))
            L = D._q34_corr_chol(theta, q)
            R = D._q34_corr_from_theta(theta, q)
            @test L ≈ ref
            @test R ≈ ref * ref'
            @test D._q34_corr_from_theta(theta) ≈ R
            @test diag(R) ≈ ones(q)
            @test isposdef(Symmetric(R))
            @test D._q34_corr_from_theta(zeros(np), q) == Matrix{Float64}(I, q, q)
            @test_throws DimensionMismatch D._q34_corr_chol(zeros(np - 1), q)
            @test_throws DimensionMismatch D._q34_corr_chol(zeros(np + 1), q)
            for bad in (Inf, -Inf, NaN)
                t = copy(theta); t[end] = bad
                @test_throws ArgumentError D._q34_corr_chol(t, q)
                @test_throws ArgumentError D._q34_corr_from_theta(t, q)
            end
        end
        @test_throws DimensionMismatch D._q34_corr_from_theta([0.2, 0.3])
        @test_throws DimensionMismatch D._q34_corr_from_theta(zeros(5))
        # Free parameters are unbounded, unlike the resulting correlations.
        L = D._q34_corr_chol([1e200, -1e250, 1e250], 3)
        @test all(isfinite, L)
        @test all(>(0), diag(L))
        @test diag(L * L') ≈ ones(3)
        @test L[3, 1] ≈ -inv(sqrt(2.0))
        @test L[3, 2] ≈ inv(sqrt(2.0))
        @test eltype(D._q34_corr_chol(Float32[0.3], 2)) === Float32
    end

    @testset "REML admission and fixed designs" begin
        X = [ones(6) collect(1.0:6.0)]
        S = ones(6, 1)
        y = randn(rng, 6)
        @test D._gaussian_block_reml_gate([], X, S, "test block") === nothing
        @test D._gaussian_block_reml_gate([], X, 2 .* S, "test block") === nothing
        @test_throws ArgumentError D._gaussian_block_reml_gate([:sd], X, S, "test block")
        @test_throws ArgumentError D._gaussian_block_reml_gate([], X, X, "test block")
        @test_throws ArgumentError D._gaussian_block_reml_gate([], X, X[:, 2:2], "test block")
        @test_throws ArgumentError D._gaussian_block_reml_gate([], X, zeros(6, 1), "test block")
        @test_throws ArgumentError D._gaussian_block_reml_gate([], ones(6, 2), S, "test block")
        @test_throws DimensionMismatch D._gaussian_block_reml_gate([], X, ones(5, 1), "test block")
        @test_throws ArgumentError D._gaussian_block_reml_gate([], zeros(0, 1), zeros(0, 1), "test block")
        @test_throws ArgumentError D._gaussian_block_reml_gate([], fill(NaN, 6, 1), S, "test block")
        @test_throws ArgumentError D._gaussian_block_reml_gate([], X, fill(Inf, 6, 1), "test block")
        @test D._q34_check_fixed(y, X, S, ["a", "b"], ["s"]) === nothing
        @test D._q34_check_fixed(y, zeros(6, 0), S, String[], ["s"]) === nothing
        @test_throws DimensionMismatch D._q34_check_fixed(y, X, S, ["a"], ["s"])
        @test_throws DimensionMismatch D._q34_check_fixed(y, X[1:5, :], S, ["a", "b"], ["s"])
        @test_throws ArgumentError D._q34_check_fixed(fill(NaN, 6), X, S, ["a", "b"], ["s"])
        @test_throws ArgumentError D._q34_check_fixed(y, X, fill(Inf, 6, 1), ["a", "b"], ["s"])
        @test_throws ArgumentError D._q34_check_fixed(Float64[], zeros(0, 1), zeros(0, 1), ["a"], ["s"])
    end

    @testset "Group and correlated block descriptors" begin
        n = 6; G = 3
        gi = [1, 1, 2, 2, 3, 3]
        U = [ones(n) randn(rng, n) randn(rng, n)]
        Zgs = [ones(G, 1) for _ in 1:3]
        nm = [["(Intercept)"] for _ in 1:3]
        keys = [:sd_g0, :sd_gx, :sd_gz]
        members = [:intercept, :x, :z]
        check = D._q34_check_block
        @test check(n, 3, U, Zgs, gi, G, nm, keys, members) === nothing
        @test D._q34_check_groups(gi, 4, n) === nothing
        @test_throws ArgumentError D._q34_check_groups(gi, 0, n)
        @test_throws ArgumentError D._q34_check_groups([0, 1, 2, 2, 3, 3], G, n)
        @test_throws ArgumentError D._q34_check_groups(gi, 2, n)
        @test_throws DimensionMismatch D._q34_check_groups(gi, G, n + 1)
        @test_throws DimensionMismatch D._q34_check_sd_design(ones(2, 1), G, ["s"])
        @test_throws DimensionMismatch D._q34_check_sd_design(ones(G, 2), G, ["s"])
        @test_throws ArgumentError D._q34_check_sd_design(fill(NaN, G, 1), G, ["s"])
        @test_throws ArgumentError check(n, 5, U, Zgs, gi, G, nm, keys, members)
        @test_throws DimensionMismatch check(n, 3, U[:, 1:2], Zgs, gi, G, nm, keys, members)
        @test_throws DimensionMismatch check(n, 3, U, Zgs[1:2], gi, G, nm, keys, members)
        @test_throws DimensionMismatch check(n, 3, U, Zgs, gi, G, nm, keys[1:2], members)
        @test_throws ArgumentError check(n, 3, U, Zgs, gi, G, nm, keys, [:intercept, :x, :x])
        @test_throws ArgumentError check(n, 3, U, Zgs, gi, G, nm, keys, [:a, :x, :z])
        @test_throws ArgumentError check(n, 3, U, Zgs, gi, G, nm, fill(:sd, 3), members)
        badU = copy(U); badU[2, 3] = Inf
        @test_throws ArgumentError check(n, 3, badU, Zgs, gi, G, nm, keys, members)
    end

    @testset "Crossed block and independent-term contracts" begin
        n = 6; gi = [1, 1, 2, 2, 3, 3]
        bk = (grp = :g, q = 2, members = [:intercept, :x],
              U = [ones(n) randn(rng, n)], Zgs = [ones(3, 1), ones(3, 1)],
              gidx = gi, G = 3, nmsds = [["s0"], ["sx"]], keys = [:sg0, :sgx])
        bk2 = merge(bk, (grp = :j, keys = [:sj0, :sjx]))
        e = (grp = :h, mem = :intercept, gidx = [1, 2, 1, 2, 1, 2], G = 2,
             Zg = ones(2, 1), nm = ["s"], block = :sh, w = nothing)
        slope = merge(e, (mem = :z, w = randn(rng, n), block = :shz))
        check = D._cc_check_terms
        @test check(n, [bk], [e]) === nothing
        @test check(n, [bk], [e, slope]) === nothing
        @test check(n, [bk, bk2], NamedTuple[]) === nothing
        @test check(n, [bk], [merge(slope, (grp = :g,))]) === nothing
        @test_throws ArgumentError check(n, NamedTuple[], [e])
        @test_throws ArgumentError check(n, [bk, bk], NamedTuple[])
        @test_throws ArgumentError check(n, [bk, merge(bk2, (keys = bk.keys,))], NamedTuple[])
        @test_throws ArgumentError check(n, [bk], [e, e])
        @test_throws ArgumentError check(n, [bk], [merge(e, (grp = :g,))])
        @test_throws ArgumentError check(n, [bk], [merge(slope, (grp = :g, mem = :x))])
        @test_throws ArgumentError check(n, [bk], [merge(e, (block = :sg0,))])
        @test_throws ArgumentError check(n, [bk], [merge(e, (w = ones(n),))])
        @test_throws ArgumentError check(n, [bk], [merge(slope, (w = nothing,))])
        @test_throws DimensionMismatch check(n, [bk], [merge(slope, (w = ones(n - 1),))])
        @test_throws ArgumentError check(n, [bk], [merge(slope, (w = fill(Inf, n),))])
        @test_throws ArgumentError check(n, [bk], [merge(e, (gidx = zeros(Int, n),))])
        @test_throws DimensionMismatch check(n, [bk], [merge(e, (Zg = ones(3, 1),))])
        @test_throws ArgumentError check(n, [bk], [merge(e, (Zg = fill(NaN, 2, 1),))])
    end

    @testset "Term classification and routing boundaries" begin
        one_term = StatsModels.ConstantTerm(1)
        zero_term = StatsModels.ConstantTerm(0)
        x = StatsModels.Term(:x)
        @test D._cc_term_kind(one_term) == (:intercept, nothing)
        @test D._cc_term_kind(zero_term) === nothing
        @test D._cc_term_kind(x) === nothing
        @test D._re_multi_corr_vars(x) === nothing
        @test D._corr_crossed_split([]) === nothing
        @test D._corr_crossed_split([(one_term, :g)]) === nothing
        @test D._corr_crossed_split([(one_term, :g), (one_term, :h)]) === nothing
        block = StatsModels.FunctionTerm(+, [one_term, x], :(1 + x))
        slope = StatsModels.FunctionTerm(+, [zero_term, x], :(0 + x))
        @test D._re_multi_corr_vars(block) == [:x]
        @test D._re_multi_corr_vars(slope) === nothing
        @test D._cc_term_kind(slope) == (:slope, :x)
        @test D._cc_term_kind(block) === nothing
        @test D._corr_crossed_split([(block, :g)]) === nothing
        @test D._corr_crossed_split([(block, :g), (one_term, :h)]) == ([1], [2])
        @test D._corr_crossed_split([(slope, :h), (block, :g)]) == ([2], [1])
        @test D._corr_crossed_split([(block, :g), (block, :h)]) == ([1, 2], Int[])
        @test D._corr_crossed_split([(block, :g), (x, :h)]) === nothing
    end
end

end # module TestW15aGaussianReSparseQ34CrossedGuards
