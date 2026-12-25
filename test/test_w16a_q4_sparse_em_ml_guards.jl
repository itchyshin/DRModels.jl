module TestW16aQ4SparseEmMlGuards

using Test, Random, LinearAlgebra, SparseArrays, DRModels
using ForwardDiff

function fixture()
    rng = Random.Xoshiro(160401)
    G = 3
    group = repeat(1:G, 4)
    n = length(group)
    X = ones(n, 1)
    y1 = randn(rng, n)
    y2 = 0.2 .* y1 .+ randn(rng, n)
    Q = sparse([2.0 -0.2 0.0; -0.2 1.8 -0.1; 0.0 -0.1 1.6])
    prob, Q = DRModels.make_problem_from_Q(Q, y1, y2, X, X, X, X, X; group=group)
    β = (mu1=[0.0], mu2=[0.0], s1=[0.0], s2=[0.0], rho=[0.0])
    L = Matrix{Float64}(I, 4, 4) .* 0.25
    L[2, 1] = 0.04
    L[4, 2] = -0.02
    Λ = L * L'
    P = DRModels.prior_precision(Q, inv(Λ))
    W = DRModels.whitened_prior(Q, L)
    u = 0.03 .* randn(rng, 4 * G)
    return (; G, group, n, X, y1, y2, Q, prob, β, L, Λ, P, W, u)
end

function changed(A, i, x)
    B = copy(A)
    B[i] = x
    return B
end

@testset "W16A q=4 sparse EM and ML guards" begin
    f = fixture()
    (; G, group, n, X, y1, y2, Q, prob, β, L, Λ, P, W, u) = f
    I4 = Matrix{Float64}(I, 4, 4)
    badQ = copy(Q); badQ[1, 1] = Inf
    badP = copy(P); badP[1, 1] = NaN
    badβ = merge(β, (rho=[Inf],))
    shortβ = merge(β, (mu1=Float64[],))
    shortQ = Q[1:2, 1:2]
    shortP = P[1:end-1, 1:end-1]
    shortu = u[1:end-1]
    badu = changed(u, 1, NaN)

    @testset "trust radius and structural precision" begin
        step = [1.0, -2.0]
        @test DRModels.cap_newton_step(step) === step
        @test DRModels.cap_newton_step(step, 1.0) == [0.5, -1.0]
        @test DRModels.cap_newton_step(zeros(3)) == zeros(3)
        @test_throws ArgumentError DRModels.cap_newton_step(Float64[])
        @test_throws ArgumentError DRModels.cap_newton_step(Union{Missing,Float64}[1.0, missing])
        @test_throws ArgumentError DRModels.cap_newton_step(Any[1.0, nothing])
        @test DRModels.cap_newton_step(view(step, :), 1) == [0.5, -1.0]
        for x in (NaN, Inf, -Inf)
            @test_throws ArgumentError DRModels.cap_newton_step([1.0, x])
        end
        for x in (0.0, -1.0, NaN, Inf)
            @test_throws ArgumentError DRModels.cap_newton_step(step, x)
        end
        P0 = DRModels.prior_precision(Q, I4)
        @test Matrix(P0) == kron(Matrix(Q), I4)
        @test nnz(P0) == 16 * nnz(Q)
        @test size(DRModels.prior_precision(Q, ones(1, 1))) == size(Q)
        for A in (spzeros(0, 0), spzeros(2, 3), badQ)
            @test_throws ArgumentError DRModels.prior_precision(A, I4)
        end
        for A in (zeros(0, 0), zeros(4, 3), changed(I4, 1, NaN))
            @test_throws ArgumentError DRModels.prior_precision(Q, A)
        end
    end

    @testset "problem construction and masked responses" begin
        makeQ(A=Q; a=y1, b=y2, designs=(X, X, X, X, X), idx=group) =
            DRModels.make_problem_from_Q(A, a, b, designs...; group=idx)
        @test prob.leaf_node == group
        @test prob.n_total == G
        @test all(prob.obs1) && all(prob.obs2)
        @test makeQ(Matrix(Q); idx=Float64.(group))[1].leaf_node == group
        @test makeQ(; idx=view(group, :))[1].leaf_node == group
        @test_throws ArgumentError makeQ(; designs=(fill(missing, n, 1), X, X, X, X))
        zero_prob, _ = makeQ(; designs=(X, X, X, X, zeros(n, 0)))
        zero_β = merge(β, (rho=Float64[],))
        @test DRModels.leaf_etas(zero_prob, zero_β)[5] == zeros(n)
        masked, _ = makeQ(; a=changed(y1, 1, NaN), b=changed(y2, 2, NaN))
        @test !masked.obs1[1] && !masked.obs2[2]
        @test masked.y1[1] == masked.y2[2] == 0.0
        @test isfinite(DRModels.joint_nll(masked, P, u, β))
        @test_throws ArgumentError makeQ(; a=Float64[], b=Float64[], idx=Int[])
        @test_throws ErrorException makeQ(; b=y2[2:end])
        @test_throws ArgumentError makeQ(; a=changed(y1, 1, Inf))
        @test_throws ArgumentError makeQ(; b=changed(y2, 1, -Inf))
        @test_throws ErrorException makeQ(; idx=group[2:end])
        for x in (0.0, -1.0, G + 1.0)
            @test_throws ErrorException makeQ(; idx=changed(Float64.(group), 1, x))
        end
        for x in (1.5, Inf, NaN)
            @test_throws ArgumentError makeQ(; idx=changed(Float64.(group), 1, x))
        end
        for j in 1:5
            @test_throws ErrorException makeQ(; designs=ntuple(k -> k == j ? ones(n-1, 1) : X, 5))
            @test_throws ArgumentError makeQ(; designs=ntuple(k -> k == j ? changed(X, 1, Inf) : X, 5))
        end
        nonsym = Matrix(Q); nonsym[1, 2] += 1.0
        for A in (zeros(0, 0), zeros(2, 3), badQ, nonsym)
            @test_throws ArgumentError makeQ(A)
        end
        @test_throws ErrorException makeQ(-Matrix(Q))

        # A deterministic four-leaf star, with the root at node five.
        Qt = spdiagm(0 => [1.0, 1.0, 1.0, 1.0, 4.0])
        for i in 1:4
            Qt[i, 5] = Qt[5, i] = -1.0
        end
        phy = DRModels.AugmentedPhy{Float64}(4, 5, Qt, collect(1:4),
            ["a", "b", "c", "d"], ones(4), 5)
        species = repeat(1:4, 3)
        makephy(tree=phy; idx=species, a=y1, b=y2, design=X) =
            DRModels.make_problem(tree, a, b, design, X, X, X, X; species=idx)
        # AugmentedPhy stores the leaf and total counts in its declared order.
        if phy.n_total != 5
            phy = DRModels.AugmentedPhy{Float64}(5, 4, Qt, collect(1:4),
                ["a", "b", "c", "d"], ones(4), 5)
        end
        treeprob, treeQ = makephy(phy; a=changed(y1, 2, NaN))
        @test treeprob.leaf_node == species
        @test !treeprob.obs1[2]
        @test Matrix(treeQ) == I4
        @test_throws ArgumentError makephy(phy; idx=species[2:end])
        for x in (0, 5)
            @test_throws ArgumentError makephy(phy; idx=changed(species, 1, x))
        end
        @test_throws ArgumentError makephy(phy; idx=changed(Float64.(species), 1, 1.5))
        @test_throws ArgumentError makephy(phy; b=y2[2:end])
        @test_throws ArgumentError makephy(phy; a=changed(y1, 1, Inf))
        @test_throws ArgumentError makephy(phy; design=ones(n-1, 1))
        @test_throws ArgumentError makephy(phy; design=changed(X, 1, NaN))
        badphy = deepcopy(phy); badphy.leaf_indices[1] = phy.root_index
        @test_throws ArgumentError makephy(badphy)
        badphy = deepcopy(phy); badphy.Q_topology[1, 1] = Inf
        @test_throws ArgumentError makephy(badphy)
        badphy = deepcopy(phy); pop!(badphy.leaf_indices)
        @test_throws ArgumentError makephy(badphy)
        badphy = deepcopy(phy); badphy.leaf_indices[2] = badphy.leaf_indices[1]
        @test_throws ArgumentError makephy(badphy)
    end

    @testset "coefficient blocks and mutable problem invariants" begin
        η = DRModels.leaf_etas(prob, β)
        @test length(η) == 5
        @test all(x -> x == zeros(n), η)
        for key in keys(β), b in (Float64[], [0.0, 1.0], [NaN], [Inf])
            invalid = merge(β, NamedTuple{(key,)}((b,)))
            @test_throws ArgumentError DRModels.leaf_etas(prob, invalid)
        end
        @test_throws ArgumentError DRModels.leaf_etas(prob, (mu1=[0.0],))
        @test_throws ArgumentError DRModels.leaf_etas(prob, merge(β, (rho=[missing],)))
        @test DRModels.leaf_etas(prob, merge(β, (rho=view(β.rho, :),))) == η
        for key in (:y2, :obs1, :obs2, :leaf_node)
            broken = deepcopy(prob)
            pop!(getproperty(broken, key))
            @test_throws ArgumentError DRModels.leaf_etas(broken, β)
        end
        for t in (0, G + 1)
            broken = deepcopy(prob); broken.leaf_node[1] = t
            @test_throws ArgumentError DRModels.joint_nll(broken, P, u, β)
            @test_throws ArgumentError DRModels.build_Huu(broken, W, u, β)
            @test_throws ArgumentError DRModels.mstep_beta(broken, u, β)
        end
        for key in (:y1, :y2, :X1, :X2, :Xs1, :Xs2, :Xr)
            broken = deepcopy(prob); getproperty(broken, key)[1] = Inf
            @test_throws ArgumentError DRModels.leaf_etas(broken, β)
        end
        masked = deepcopy(prob); masked.obs1[1] = false; masked.y1[1] = NaN
        @test isfinite(DRModels.joint_nll(masked, P, u, β))
        for (N, p) in ((0, G), (G, 0), (G, G+1))
            broken = DRModels.AugProblem(prob.phy, N, p, group, y1, y2, X, X, X, X, X)
            @test_throws ArgumentError DRModels.leaf_etas(broken, β)
        end
        emptyprob = DRModels.AugProblem(prob.phy, G, G, Int[], Float64[], Float64[],
            zeros(0, 1), zeros(0, 1), zeros(0, 1), zeros(0, 1), zeros(0, 1))
        @test_throws ArgumentError DRModels.leaf_etas(emptyprob, β)
    end

    @testset "whitening and joint kernel identities" begin
        v = DRModels.u_to_whitened(W, u)
        @test DRModels.whitened_to_u(W, v) ≈ u
        @test DRModels.u_to_whitened(W, DRModels.whitened_to_u(W, v)) ≈ v
        T = kron(Matrix{Float64}(I, G, G), L)
        @test T * v ≈ u
        @test DRModels.joint_nll(prob, P, u, β) ≈ DRModels.joint_nll(prob, W, v, β)
        @test DRModels.joint_grad(prob, W, v, β) ≈ T' * DRModels.joint_grad(prob, P, u, β)
        for build in (DRModels.build_Huu, DRModels.build_Huu_expected)
            H = build(prob, P, u, β)
            Hw = build(prob, W, v, β)
            @test Matrix(Hw) ≈ T' * Matrix(H) * T
            @test H.colptr == P.colptr && H.rowval == P.rowval
        end
        @test DRModels.WhitenedPrior(W.Pw, W.L, W.Q).L == L
        @test_throws ArgumentError DRModels.WhitenedPrior(shortP, L, Q)
        @test_throws ArgumentError DRModels.WhitenedPrior(badP, L, Q)
        @test_throws ArgumentError DRModels.WhitenedPrior(W.Pw, L, badQ)
        @test_throws ArgumentError DRModels.WhitenedPrior(W.Pw, L, spzeros(3, 2))
        upper = copy(L); upper[1, 2] = 0.1
        for A in (zeros(3, 3), zeros(4, 3), upper, changed(L, 1, 0.0),
                  changed(L, 1, -1.0), changed(L, 1, NaN), changed(L, 2, Inf))
            @test_throws ArgumentError DRModels.whitened_prior(Q, A)
            @test_throws ArgumentError DRModels.WhitenedPrior(W.Pw, A, Q)
        end
        for transform in (DRModels.whitened_to_u, DRModels.u_to_whitened)
            for x in (shortu, zeros(4 * (G+1)), Float64[], badu, changed(u, 1, Inf))
                @test_throws ArgumentError transform(W, x)
            end
            broken = deepcopy(W); broken.L[1, 1] = 0.0
            @test_throws ArgumentError transform(broken, u)
        end
        smallW = DRModels.whitened_prior(shortQ, L)
        for kernel in (DRModels.build_Huu, DRModels.build_Huu_expected,
                       DRModels.joint_grad, DRModels.joint_nll)
            for prior in (P, W)
                @test_throws ArgumentError kernel(prob, prior, shortu, β)
                @test_throws ArgumentError kernel(prob, prior, badu, β)
                @test_throws ArgumentError kernel(prob, prior, u, badβ)
                @test_throws ArgumentError kernel(prob, prior, u, shortβ)
            end
            for prior in (shortP, badP, smallW)
                @test_throws ArgumentError kernel(prob, prior, u, β)
            end
            broken = deepcopy(W); broken.Pw[1, 1] = Inf
            @test_throws ArgumentError kernel(prob, broken, u, β)
            broken = deepcopy(W); broken.Q[1, 1] = NaN
            @test_throws ArgumentError kernel(prob, broken, u, β)
            broken = deepcopy(W); broken.L[2, 2] = 0.0
            @test_throws ArgumentError kernel(prob, broken, u, β)
        end
    end

    @testset "ridge and sparse Cholesky contracts" begin
        H = DRModels.prior_precision(Q, I4)
        original = copy(H)
        for ridge in (0.0, 1e-3)
            Hr = DRModels._add_diag(H, ridge)
            @test Hr !== H
            @test Hr.colptr == H.colptr && Hr.rowval == H.rowval
            @test Matrix(Hr) ≈ Matrix(H) + ridge * I
            @test H == original
        end
        for ridge in (-1.0, NaN, Inf)
            @test_throws ArgumentError DRModels._add_diag(H, ridge)
        end
        for A in (spzeros(0, 0), spzeros(2, 3))
            @test_throws ArgumentError DRModels._add_diag(A, 0.1)
            @test_throws ArgumentError DRModels.sparse_pd_chol(A)
        end
        @test_throws ArgumentError DRModels._add_diag(spzeros(3, 3), 0.1)
        @test_throws ArgumentError DRModels._add_diag(badP, 0.1)
        cache = DRModels.CholPatternCache()
        for ref in (nothing, cache)
            ch, ridge = DRModels.sparse_pd_chol(H; chol_ref=ref)
            @test issuccess(ch) && ridge == 0.0
            @test H * (ch \ u) ≈ u
            chbad, flag = DRModels.sparse_pd_chol(badP; chol_ref=ref)
            @test flag == Inf && issuccess(chbad)
            @test chbad \ u ≈ u
        end
        ch, ridge = DRModels.sparse_pd_chol(spdiagm(0 => [-0.01, 1.0, 2.0]))
        @test issuccess(ch) && isfinite(ridge) && ridge > 0
    end

    @testset "E-step and M-step guards" begin
        for prior in (P, W)
            for x in (0.0, -1.0, NaN, Inf)
                @test_throws ArgumentError DRModels.estep_mode(prob, prior, β; tol=x)
                @test_throws ArgumentError DRModels.estep_mode(prob, prior, β; trust=x)
                @test_throws ArgumentError DRModels.estep_mode(prob, prior, β; gswitch=x)
            end
            for k in (0, -1, 1.5, true)
                @test_throws ArgumentError DRModels.estep_mode(prob, prior, β; n_newton=k)
            end
            @test_throws ArgumentError DRModels.estep_mode(prob, prior, β; u0=shortu)
            @test_throws ArgumentError DRModels.estep_mode(prob, prior, β; u0=badu)
            @test_throws ArgumentError DRModels.estep_mode(prob, prior, badβ)
        end
        @test_throws ArgumentError DRModels.estep_mode(prob, shortP, β)
        @test_throws ArgumentError DRModels.estep_mode(prob, badP, β)
        mode, ch, H = DRModels.estep_mode(prob, P, β)
        @test length(mode) == 4 * G && all(isfinite, mode)
        @test issuccess(ch) && size(H) == size(P)
        @test norm(DRModels.joint_grad(prob, P, mode, β)) < 1e-5
        @test H ≈ DRModels.build_Huu(prob, P, mode, β)
        warm, _, _ = DRModels.estep_mode(prob, P, β; u0=mode)
        @test warm ≈ mode atol=1e-6
        vw, cw, _ = DRModels.estep_mode(prob, W, β; chol_ref=DRModels.CholPatternCache())
        @test DRModels.whitened_to_u(W, vw) ≈ mode atol=1e-5
        @test DRModels.laplace_ll(prob, P, β, mode, ch) ≈ DRModels.laplace_ll(prob, W, β, vw, cw) atol=1e-5
        @test DRModels.laplace_ll(prob, badP, β, mode, ch) == -Inf
        @test DRModels.laplace_ll(prob, P, β, badu, ch) == -Inf
        @test DRModels.laplace_ll(prob, W, β, badu, cw) == -Inf
        broken = deepcopy(W); broken.L[1, 1] = 0.0
        @test DRModels.laplace_ll(prob, broken, β, vw, cw) == -Inf

        Λnew = DRModels.mstep_Lambda(prob, Q, mode, ch)
        @test size(Λnew) == (4, 4) && issymmetric(Λnew)
        @test isposdef(Λnew) && all(isfinite, Λnew)
        for A in (shortQ, badQ)
            @test_throws ArgumentError DRModels.mstep_Lambda(prob, A, mode, ch)
        end
        for x in (shortu, badu)
            @test_throws ArgumentError DRModels.mstep_Lambda(prob, Q, x, ch)
            @test_throws ArgumentError DRModels.mstep_beta(prob, x, β)
        end
        @test_throws ArgumentError DRModels.mstep_Lambda(prob, Q, mode, cholesky(Symmetric(Q)))
        @test_throws ArgumentError DRModels.mstep_Lambda(prob, Q, mode, nothing)
        @test_throws ArgumentError DRModels.mstep_Lambda(prob, Q, mode, cholesky(Symmetric(Matrix(P))))
        failed = cholesky(Symmetric(-P); check=false)
        @test !issuccess(failed)
        @test_throws ArgumentError DRModels.mstep_Lambda(prob, Q, mode, failed)
        for b in (badβ, shortβ)
            @test_throws ArgumentError DRModels.mstep_beta(prob, mode, b)
        end
        for k in (0, -1, 1.5)
            @test_throws ArgumentError DRModels.mstep_beta(prob, mode, β; n_newton=k)
        end
        for x in (0.0, -1.0, Inf, NaN)
            @test_throws ArgumentError DRModels.mstep_beta(prob, mode, β; tol=x)
        end
        βnew = DRModels.mstep_beta(prob, mode, β; n_newton=2)
        @test keys(βnew) == keys(β)
        @test all(b -> length(b) == 1 && all(isfinite, b), values(βnew))
        @test DRModels.joint_nll(prob, P, mode, βnew) <= DRModels.joint_nll(prob, P, mode, β) + 1e-8
    end

    @testset "log-Cholesky conversion and Dual propagation" begin
        v = DRModels.Λ_to_lc(Λ)
        @test v isa Vector{Float64} && length(v) == 10
        @test DRModels.lc_to_Λ(v) ≈ Λ
        @test DRModels.lc_to_Λ(zeros(10)) == I4
        @test DRModels.lc_to_Λ(ones(Int, 10)) ≈ DRModels.lc_to_Λ(ones(10))
        @test eltype(DRModels.lc_to_Λ(zeros(Float32, 10))) == Float32
        @test DRModels.lc_to_Λ(view(v, :)) ≈ Λ
        @test_throws ArgumentError DRModels.lc_to_Λ(fill(missing, 10))
        @test DRModels.Λ_to_lc(I4) == zeros(10)
        @test DRModels.Λ_to_lc(sparse(Λ)) ≈ v
        @test Matrix(DRModels._lg_chol_L(sparse(Λ))) ≈ L
        @test_throws ArgumentError DRModels.Λ_to_lc(fill(missing, 4, 4))
        @test DRModels._lg_chol_L(fill(missing, 4, 4)) === nothing
        @test Matrix(DRModels._lg_chol_L(Λ)) ≈ L
        for x in (zeros(9), zeros(11), zeros(2, 5), changed(v, 1, Inf), changed(v, 3, NaN))
            @test_throws ArgumentError DRModels.lc_to_Λ(x)
        end
        for A in (zeros(3, 3), zeros(4, 5), zeros(0, 0))
            @test_throws ArgumentError DRModels.Λ_to_lc(A)
            @test_throws ArgumentError DRModels._lg_chol_L(A)
            @test_throws ArgumentError DRModels.L_given_Λ(prob, Q, β, A)
        end
        asym = copy(Λ); asym[1, 2] += 0.5
        for A in (zeros(4, 4), -I4, asym, changed(Λ, 1, NaN), changed(Λ, 2, Inf))
            @test_throws ArgumentError DRModels.Λ_to_lc(A)
            @test DRModels._lg_chol_L(A) === nothing
            @test DRModels.L_given_Λ(prob, Q, β, A) == -Inf
            @test_throws ArgumentError DRModels.lambda_ml_step(prob, Q, β, A)
        end
        jac = ForwardDiff.jacobian(x -> vec(DRModels.lc_to_Λ(x)), v)
        @test size(jac) == (16, 10) && all(isfinite, jac)
        @test jac[1, 1] ≈ 2 * Λ[1, 1]
        roundtrip = ForwardDiff.jacobian(x -> DRModels.Λ_to_lc(DRModels.lc_to_Λ(x)), v)
        @test roundtrip ≈ Matrix{Float64}(I, 10, 10) atol=1e-10
        @test all(isfinite, ForwardDiff.gradient(x -> sum(DRModels.lc_to_Λ(x)), v))
    end

    @testset "ML probes, fit controls and monotonicity" begin
        for k in (0, -1, 1.5)
            @test_throws ArgumentError DRModels.L_given_Λ(prob, Q, β, Λ; nit=k)
            @test_throws ArgumentError DRModels.fit_ml(prob, Q, β, Λ; n_lam=k, verbose=false)
        end
        for x in (0.0, -1.0, Inf, NaN)
            @test_throws ArgumentError DRModels.lambda_ml_step(prob, Q, β, Λ; h=x)
        end
        for fun in (DRModels.L_given_Λ, DRModels.lambda_ml_step)
            @test_throws ArgumentError fun(prob, shortQ, β, Λ)
            @test_throws ArgumentError fun(prob, badQ, β, Λ)
            @test_throws ArgumentError fun(prob, Q, shortβ, Λ)
            @test_throws ArgumentError fun(prob, Q, badβ, Λ)
        end
        for fit in (DRModels.fit_em_aug, DRModels.fit_ml)
            for k in (0, -1, 1.5)
                @test_throws ArgumentError fit(prob, Q, β, Λ; max_em=k, verbose=false)
            end
            for x in (0.0, -1.0, NaN, Inf)
                @test_throws ArgumentError fit(prob, Q, β, Λ; tol=x, verbose=false)
            end
            for A in (shortQ, badQ)
                @test_throws ArgumentError fit(prob, A, β, Λ; verbose=false)
            end
            for b in (badβ, shortβ)
                @test_throws ArgumentError fit(prob, Q, b, Λ; verbose=false)
            end
            asym = copy(Λ); asym[1, 2] += 0.5
            for A in (zeros(3, 3), zeros(4, 5), zeros(4, 4), -I4, asym,
                      changed(Λ, 1, NaN), changed(Λ, 2, Inf))
                @test_throws ArgumentError fit(prob, Q, β, A; verbose=false)
            end
        end
        ll = DRModels.L_given_Λ(prob, Q, β, Λ)
        @test isfinite(ll)
        Λstep, llstep = DRModels.lambda_ml_step(prob, Q, β, Λ)
        @test isposdef(Λstep) && isfinite(llstep)
        @test llstep >= ll - 1e-8
        em = DRModels.fit_em_aug(prob, Q, β, Λ; max_em=1, verbose=false)
        @test em.iters == 1 && length(em.ll_hist) == 2
        @test all(isfinite, em.ll_hist) && all(diff(em.ll_hist) .>= -1e-7)
        @test em.loglik == last(em.ll_hist) && isposdef(em.Λ)
        @test length(em.u) == 4 * G && all(isfinite, em.u)
        ml = DRModels.fit_ml(prob, Q, β, Λ; max_em=1, n_lam=1, verbose=false)
        @test ml.iters == 1 && length(ml.hist) == 2
        @test all(isfinite, ml.hist) && all(diff(ml.hist) .>= -1e-6)
        @test ml.loglik == last(ml.hist) && isposdef(ml.Λ)
    end
end

end # module TestW16aQ4SparseEmMlGuards
