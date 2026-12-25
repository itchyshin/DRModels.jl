module TestW16aQ4RemlBootstrapLocscaleGuards

using Test, Random, LinearAlgebra, SparseArrays, DRModels
using ForwardDiff

const D = DRModels

# Construct the small augmented problem in the package's declared field order.
# Repeated leaves exercise the distinction between observations and latent nodes.
function q4_fixture(; kr=1)
    rng = Random.Xoshiro(1602)
    G = 3
    leaf = repeat(collect(1:G), inner=4)
    n = length(leaf)
    X = ones(n, 1)
    y1 = repeat([-1.0, -0.5, 0.5, 1.0], G)
    y2 = repeat([-0.5, 1.0, -1.0, 0.5], G)
    y1 .+= 0.001 .* randn(rng, n)
    y2 .+= 0.001 .* randn(rng, n)
    fields = (phy=D._placeholder_aug_phy(G), p=G, n=n, nobs=n, n_total=G, n_leaves=G, q=4,
              leaf_node=leaf, y1=y1, y2=y2, X1=copy(X), X2=copy(X),
              Xs1=copy(X), Xs2=copy(X), Xr=ones(n, kr),
              obs1=trues(n), obs2=trues(n))
    args = map(k -> getproperty(fields, k), fieldnames(D.AugProblem))
    prob = D.AugProblem(args...)
    Q = spdiagm(0 => fill(10.0, G))
    P = spdiagm(0 => fill(1000.0, 4G))
    beta = (mu1=[0.0], mu2=[0.0], s1=[0.0], s2=[0.0], rho=zeros(kr))
    Lam = Matrix(0.01I(4))
    phi = D.pack_phi(prob, beta.rho, Lam)
    return prob, Q, P, beta, Lam, phi, zeros(4G)
end

function corrupt(x, value)
    z = copy(x)
    z[1] = value
    return z
end

@testset "Wave 16A q4 REML and bootstrap / locscale guards" begin
    @testset "REML packing, layout and AD" begin
        for kr in (0, 1)
            prob, Q, P, b, Lam, phi, u = q4_fixture(; kr)
            rho, lc = D.unpack_phi(prob, phi)
            @test length(phi) == kr + 10
            @test rho == b.rho
            @test D.lc_to_Λ(lc) ≈ Lam
            @test D.pack_phi(prob, rho, Lam) ≈ phi
            @test D.unpack_phi(prob, view(phi, :)) == (rho, lc)
            J = ForwardDiff.jacobian(x -> vcat(D.unpack_phi(prob, x)...), phi)
            @test J == Matrix{Float64}(I, length(phi), length(phi))
            bv = D._reml_beta_vec(prob, b)
            @test D._reml_beta_nt(prob, bv, rho) == b
            @test ForwardDiff.gradient(x -> sum(D._reml_beta_nt(prob, x, rho).s2), bv) == [0.0, 0.0, 0.0, 1.0]
            for x in (phi[1:end-1], [phi; 0.0], corrupt(phi, NaN), corrupt(phi, Inf))
                @test_throws ArgumentError D.unpack_phi(prob, x)
                @test_throws ArgumentError D.reml_objective_at(prob, Q, x)
            end
            for x in (bv[1:end-1], [bv; 1.0], corrupt(bv, -Inf), corrupt(bv, NaN))
                @test_throws ArgumentError D._reml_beta_nt(prob, x, rho)
            end
            @test_throws ArgumentError D._reml_beta_nt(prob, bv, [rho; 1.0])
            @test_throws ArgumentError D.pack_phi(prob, [rho; 0.0], Lam)
            @test_throws ArgumentError D.pack_phi(prob, rho, ones(3, 3))
            @test_throws ArgumentError D.pack_phi(prob, rho, ones(4, 3))
            @test_throws ArgumentError D.pack_phi(prob, rho, zeros(4, 4))
            @test_throws ArgumentError D.pack_phi(prob, rho, corrupt(Lam, NaN))
            @test_throws ArgumentError D.pack_phi(prob, rho, corrupt(Lam, Inf))
            asymmetric = copy(Lam); asymmetric[1, 2] = 0.5
            @test_throws ArgumentError D.pack_phi(prob, rho, asymmetric)
            if kr > 0
                @test_throws ArgumentError D.pack_phi(prob, [NaN], Lam)
                @test_throws ArgumentError D._reml_beta_nt(prob, bv, [Inf])
            end
        end
    end

    @testset "REML state, precision and controls" begin
        prob, Q, P, b, Lam, phi, u = q4_fixture()
        n = length(prob.leaf_node)
        @test D._reml_check_problem(prob) === nothing
        @test D._reml_check_start(prob, Q, 1, u, b) === nothing
        Qmissing = SparseMatrixCSC{Union{Missing,Float64},Int}(Q)
        nonzeros(Qmissing)[1] = missing
        @test_throws ArgumentError D._reml_check_start(prob, Qmissing, 1, u, b)
        warm = (mu1=b.mu1, mu2=b.mu2, s1=b.s1, s2=b.s2)
        @test D._reml_check_start(prob, Q, 1, nothing, warm) === nothing
        @test D._reml_check_covariance(Lam, "Lam") === nothing
        B, H = D._reml_border_blocks(prob, u, b)
        @test size(B) == (length(u), 4)
        @test size(H) == (4, 4)
        @test H ≈ H'
        @test all(isfinite, B) && all(isfinite, H)
        @test D._reml_border_blocks(prob, P, u, b) == (B, H)
        gu, gb = D._reml_grad_z(prob, P, u, b)
        @test length(gu) == length(u) && length(gb) == 4
        @test all(isfinite, gu) && all(isfinite, gb)
        bn = D.cond_newton_beta(prob, u, b; n_newton=2)
        @test all(isfinite, D._reml_beta_vec(prob, bn))
        @test length(D._reml_beta_vec(prob, bn)) == 4
        W = D.whitened_prior(Q, cholesky(Symmetric(Lam)).L)
        @test D._reml_check_prior(prob, W) === nothing
        Bw, Hw = D._reml_border_blocks(prob, W, u, b)
        @test Bw ≈ 0.1 .* B
        @test Hw ≈ H
        @test_throws ArgumentError D._reml_border_blocks(prob, W, u[2:end], b)
        @test_throws ArgumentError D._reml_border_blocks(prob, W, corrupt(u, NaN), b)
        for x in (u[2:end], [u; 0.0], corrupt(u, NaN), corrupt(u, Inf))
            @test_throws ArgumentError D.cond_newton_beta(prob, x, b)
            @test_throws ArgumentError D._reml_border_blocks(prob, x, b)
            @test_throws ArgumentError D._reml_grad_z(prob, P, x, b)
            @test_throws ArgumentError D._reml_joint_newton(prob, P, x, b)
            @test_throws ArgumentError D.reml_ll_and_mode(prob, Q, phi; u0=x)
        end
        for key in (:mu1, :mu2, :s1, :s2, :rho), bad in ([NaN], [Inf], Float64[], [1.0, 2.0])
            wrong = merge(b, NamedTuple{(key,)}((bad,)))
            @test_throws ArgumentError D._reml_check_beta(prob, wrong)
            @test_throws ArgumentError D._reml_border_blocks(prob, u, wrong)
            @test_throws ArgumentError D._reml_grad_z(prob, P, u, wrong)
            @test_throws ArgumentError D.cond_newton_beta(prob, u, wrong)
            @test_throws ArgumentError D.reml_ll_and_mode(prob, Q, phi; beta0=wrong)
        end
        @test_throws ArgumentError D._reml_check_beta(prob, warm)
        @test_throws ArgumentError D._reml_check_beta(prob, (mu1=[0.0],))
        @test_throws ArgumentError D._reml_check_vector(ones(1, 1), 1, "rho")
        for wrong in (spzeros(11, 11), spzeros(12, 11), spdiagm(0 => fill(NaN, 12)), spdiagm(0 => fill(Inf, 12)))
            @test_throws ArgumentError D._reml_border_blocks(prob, wrong, u, b)
            @test_throws ArgumentError D._reml_grad_z(prob, wrong, u, b)
            @test_throws ArgumentError D._reml_joint_newton(prob, wrong, u, b)
        end
        for wrong in (spzeros(2, 2), spzeros(3, 2), spdiagm(0 => fill(NaN, 3)), spdiagm(0 => fill(Inf, 3)))
            @test_throws ArgumentError D.reml_ll_and_mode(prob, wrong, phi)
            @test_throws ArgumentError D.reml_objective_at(prob, wrong, phi)
            @test_throws ArgumentError D.fit_q4_reml(prob, wrong; phi0=phi)
        end
        for tol in (0.0, -1.0, NaN, Inf)
            @test_throws ArgumentError D.cond_newton_beta(prob, u, b; tol)
            @test_throws ArgumentError D._reml_joint_newton(prob, P, u, b; tol)
            @test_throws ArgumentError D.reml_nll_exact(prob, Q, phi; joint_tol=tol)
            @test_throws ArgumentError D.fit_q4_reml(prob, Q; phi0=phi, g_tol=tol)
            @test_throws ArgumentError D.fit_q4_reml(prob, Q; phi0=phi, h_fd=tol)
        end
        for it in (0, -1)
            @test_throws ArgumentError D.cond_newton_beta(prob, u, b; n_newton=it)
            @test_throws ArgumentError D._reml_joint_newton(prob, P, u, b; max_iter=it)
            @test_throws ArgumentError D.reml_ll_and_mode(prob, Q, phi; n_newton=it)
            @test_throws ArgumentError D.reml_objective_at(prob, Q, phi; n_newton=it)
            @test_throws ArgumentError D.reml_nll_exact(prob, Q, phi; joint_iter=it)
            @test_throws ArgumentError D.fit_q4_reml(prob, Q; phi0=phi, iterations=it)
            @test_throws ArgumentError D.fit_q4_reml(prob, Q; phi0=phi, n_newton=it)
        end
        @test_throws ArgumentError D.fit_q4_reml(prob, Q)
        @test_throws ArgumentError D.fit_q4_reml(prob, Q; beta0=warm)
        @test_throws ArgumentError D.fit_q4_reml(prob, Q; beta0=b, Lambda0=zeros(3, 3))
        @test_throws ArgumentError D.fit_q4_reml(prob, Q; phi0=phi[2:end])
        @test_throws ArgumentError D.fit_q4_reml(prob, Q; phi0=corrupt(phi, Inf))
        for idx in ([0], [11], [-1, 2])
            @test_throws ArgumentError D.fit_q4_reml(prob, Q; phi0=phi, lc_zero=idx)
        end
        for t in (0, prob.n_total + 1)
            old = prob.leaf_node[1]
            try
                prob.leaf_node[1] = t
                @test_throws ArgumentError D._reml_check_problem(prob)
                @test_throws ArgumentError D._reml_border_blocks(prob, u, b)
            finally
                prob.leaf_node[1] = old
            end
        end
        for X in (prob.X1, prob.X2, prob.Xs1, prob.Xs2, prob.Xr)
            old = X[1, 1]
            try
                X[1, 1] = NaN
                @test_throws ArgumentError D._reml_check_problem(prob)
            finally
                X[1, 1] = old
            end
        end
        for (y, obs) in ((prob.y1, prob.obs1), (prob.y2, prob.obs2))
            old = y[1]
            try
                y[1] = Inf
                @test_throws ArgumentError D._reml_check_problem(prob)
                obs[1] = false
                @test D._reml_check_problem(prob) === nothing
                y[1] = NaN
                @test D._reml_check_problem(prob) === nothing
            finally
                y[1] = old
                obs[1] = true
            end
        end
        for x in (prob.y1, prob.y2, prob.obs1, prob.obs2, prob.leaf_node)
            old = pop!(x)
            try
                @test_throws ArgumentError D._reml_check_problem(prob)
            finally
                push!(x, old)
            end
        end
        @test length(prob.leaf_node) == n
        un, bh, ch, C, S, residual = D._reml_joint_newton(prob, P, u, b; max_iter=5)
        @test length(un) == length(u)
        @test size(C) == (length(u), 4)
        @test isfinite(residual) && residual >= 0
        @test all(isfinite, D._reml_beta_vec(prob, bh))
        @test issuccess(ch) && issuccess(S)
        result = D.reml_objective_at(prob, Q, phi; beta0=warm, u0=u, n_newton=10)
        @test isfinite(result.raw_reml_ll)
        @test result.reml_loglik ≈ result.raw_reml_ll + 2log(2π)
        @test length(result.u) == length(u)
        @test result.converged isa Bool
    end

    @testset "Bootstrap controls, tree and fitted predictors" begin
        @test D._q4_boot_controls(1e-4, 1) === nothing
        @test D._q4_boot_controls(Float32(1e-4), 1.0) === nothing
        @test_throws ArgumentError D._q4_boot_controls(missing, 1)
        for k in (missing, NaN, Inf, 1.5)
            @test_throws ArgumentError D._q4_boot_controls(1e-4, k)
        end
        for t in (NaN, Inf, -Inf, 0.0, -1.0)
            @test_throws ArgumentError D._q4_boot_controls(t, 10)
        end
        for k in (0, -1)
            @test_throws ArgumentError D._q4_boot_controls(1e-4, k)
        end
        Q = spdiagm(0 => ones(3))
        @test D._q4_boot_tree(Q, 4, 4, 3, [1, 2, 3]) === nothing
        @test D._q4_boot_tree(Q, 4, 1, 3, [2, 3, 4]) === nothing
        @test_throws ArgumentError D._q4_boot_tree(Q, 5, 5, 3, [1, 2, 3])
        for root in (0, 5)
            @test_throws ArgumentError D._q4_boot_tree(Q, 4, root, 3, [1, 2, 3])
        end
        for leaves in ([1, 2], [1, 2, 4], [0, 2, 3], [1, 2, 5], [1, 1, 3])
            @test_throws ArgumentError D._q4_boot_tree(Q, 4, 4, 3, leaves)
        end
        @test_throws ArgumentError D._q4_boot_tree(Q, 4, 4, 0, Int[])
        species = [1, 2, 3, 1, 2, 3]
        @test D._q4_boot_species(species, 3) === nothing
        for bad in (Int[], [0, 2], [1, 4], [1.5, 2.0], [NaN], reshape([1, 2], 1, 2))
            @test_throws ArgumentError D._q4_boot_species(bad, 3)
        end
        n = length(species)
        means = (mu1=zeros(n), mu2=ones(n))
        scales = (sigma1=ones(n), sigma2=fill(2.0, n), rho12=range(-1.0, 1.0; length=n))
        @test D._q4_boot_predictors(means, scales, n) === nothing
        @test_throws ArgumentError D._q4_boot_predictors(means, scales, 0)
        @test_throws ArgumentError D._q4_boot_predictors((mu1=zeros(n),), scales, n)
        @test_throws ArgumentError D._q4_boot_predictors(means, (sigma1=ones(n),), n)
        for key in (:mu1, :mu2), x in (zeros(n-1), fill(NaN, n), fill(Inf, n))
            bad = merge(means, NamedTuple{(key,)}((x,)))
            @test_throws ArgumentError D._q4_boot_predictors(bad, scales, n)
        end
        for key in (:sigma1, :sigma2), x in (ones(n-1), zeros(n), fill(-1.0, n), fill(NaN, n), fill(Inf, n))
            bad = merge(scales, NamedTuple{(key,)}((x,)))
            @test_throws ArgumentError D._q4_boot_predictors(means, bad, n)
        end
        for x in (zeros(n-1), fill(-1.1, n), fill(1.1, n), fill(NaN, n), fill(Inf, n))
            @test_throws ArgumentError D._q4_boot_predictors(means, merge(scales, (rho12=x,)), n)
        end
        @test D._q4_boot_table((a=ones(n), b=species), n) === nothing
        @test_throws ArgumentError D._q4_boot_table(NamedTuple(), n)
        @test_throws ArgumentError D._q4_boot_table((a=ones(n), b=ones(n-1)), n)
    end

    @testset "Bootstrap covariance, boundary and percentile contracts" begin
        Q = spdiagm(0 => [1.0, 2.0, 3.0])
        Σ = Matrix{Float64}(I, 4, 4)
        Σ[1, 2] = Σ[2, 1] = 0.4
        pairs = ((1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))
        @test D._q4_cor_offdiag(Σ, pairs) ≈ [0.4, 0, 0, 0, 0, 0]
        @test D._q4_cor_offdiag(Σ, ((2, 1),)) == [0.4]
        @test D._q4_cor_offdiag(Σ, (p for p in pairs)) == D._q4_cor_offdiag(Σ, pairs)
        F, ridge = D._q4_re_prior_chol(Q, Σ)
        @test ridge == 0.0
        @test size(F) == (12, 12)
        @test issuccess(F)
        collapsed = copy(Σ); collapsed[4, 4] = 0.0
        cor = D._q4_cor_offdiag(collapsed, pairs)
        @test all(isnan, cor[[3, 5, 6]])
        @test cor[[1, 2, 4]] ≈ [0.4, 0, 0]
        Fc, rc = D._q4_re_prior_chol(Q, collapsed)
        @test issuccess(Fc)
        @test rc in (1e-10, 1e-8, 1e-6)
        asymmetric = copy(Σ); asymmetric[1, 3] = 1.0
        for bad in (zeros(3, 3), zeros(4, 3), corrupt(Σ, NaN), corrupt(Σ, Inf), corrupt(Σ, -1.0), asymmetric)
            @test_throws ArgumentError D._q4_cor_offdiag(bad, pairs)
            @test_throws ArgumentError D._q4_re_prior_chol(Q, bad)
        end
        @test_throws ArgumentError D._q4_boot_covariance(ones(4))
        for bad in (spzeros(0, 0), spzeros(2, 3), spdiagm(0 => [1.0, NaN]), spdiagm(0 => [Inf, 1.0]))
            @test_throws ArgumentError D._q4_re_prior_chol(bad, Σ)
        end
        @test_throws ArgumentError D._q4_re_prior_chol(spdiagm(0 => [-1.0, 1.0, 1.0]), Σ)
        for p in (((0, 1),), ((1, 5),), ((1, 1),), ((1.0, 2),), ((true, 2),), ((1,),), ((1, 2, 3),), (1,))
            @test_throws ArgumentError D._q4_cor_offdiag(Σ, p)
        end
        draws = collect(1.0:12.0)
        row = D._q4_boot_row(:sd_mu1, 5.0, draws, 0.025)
        @test row.param === :sd_mu1 && row.coef == "sd_mu1"
        @test row.estimate == 5.0 && row.std_error > 0
        @test 1 <= row.lower < row.upper <= 12
        flat = D._q4_boot_row(:sd_mu2, 1.0, ones(12), 0.025)
        @test flat.std_error == 0 && flat.lower == flat.upper == 1
        boundary = D._q4_boot_row(:cor_mu1_mu2, NaN, [fill(0.25, 10); NaN; NaN], 0.025, 12)
        @test isnan(boundary.estimate)
        @test boundary.lower == boundary.upper == 0.25
        short = D._q4_boot_row(:cor_mu1_mu2, 0.0, [NaN, 0.2], 0.025, 12)
        @test isnan(short.lower) && isnan(short.upper) && isnan(short.std_error)
        emptyrow = D._q4_boot_row(:cor_mu1_mu2, NaN, Float64[], 0.025, 12)
        @test isnan(emptyrow.lower) && isnan(emptyrow.upper)
        for α in (0.0, -0.1, 0.5, 0.8, NaN, Inf)
            @test_throws ArgumentError D._q4_boot_row(:sd_mu1, 1.0, draws, α)
        end
        for attempted in (-1, 0, 11)
            @test_throws ArgumentError D._q4_boot_row(:sd_mu1, 1.0, draws, 0.025, attempted)
        end
        @test_throws ArgumentError D._q4_boot_row(:sd_mu1, NaN, draws, 0.025)
        @test_throws ArgumentError D._q4_boot_row(:cor_mu1_mu2, Inf, draws, 0.025)
        @test_throws ArgumentError D._q4_boot_row(:sd_mu1, 1.0, corrupt(draws, -Inf), 0.025)
    end

    @testset "Location-scale covariance and Dual propagation" begin
        v = [0.1, -0.2, -0.3]
        Λ = D._ls_lc_to_Λ(v)
        @test isposdef(Symmetric(Λ))
        @test D._ls_Λ_to_lc(Λ) ≈ v
        @test D._ls_lc_to_Λ(Tuple(v)) ≈ Λ
        @test D._ls_inv2x2(Λ) ≈ inv(Λ)
        @test D._ls_lc_inv2x2(v) ≈ inv(Λ)
        @test D._ls_lc_logdetΛ(v) ≈ logdet(Λ)
        @test D._ls_inv2x2([1.0 2.0; 3.0 4.0]) ≈ inv([1.0 2.0; 3.0 4.0])
        @test !all(isfinite, D._ls_inv2x2(ones(2, 2)))
        @test all(isfinite, D._ls_lc_inv2x2([0.0, 1.0, -18.0]))
        for f in (D._ls_lc_to_Λ, D._ls_lc_inv2x2, D._ls_lc_logdetΛ)
            for x in (Float64[], v[1:2], [v; 0.0], corrupt(v, NaN), corrupt(v, Inf), corrupt(v, -Inf), reshape(v, 3, 1))
                @test_throws ArgumentError f(x)
            end
        end
        for f in (D._ls_inv2x2, D._ls_Λ_to_lc)
            for M in (ones(2, 3), ones(3, 3), zeros(0, 0), corrupt(Λ, NaN), corrupt(Λ, Inf), ones(4))
                @test_throws ArgumentError f(M)
            end
        end
        for M in (ones(2, 2), [1.0 2.0; 2.0 1.0], [1.0 0.2; 0.3 1.0])
            @test_throws ArgumentError D._ls_Λ_to_lc(M)
        end
        J = ForwardDiff.jacobian(x -> vec(D._ls_lc_to_Λ(x)), v)
        @test all(isfinite, J)
        @test J[1, 1] ≈ 2exp(2v[1])
        J1 = ForwardDiff.jacobian(x -> vec(D._ls_lc_inv2x2(x)), v)
        J2 = ForwardDiff.jacobian(x -> vec(D._ls_inv2x2(D._ls_lc_to_Λ(x))), v)
        @test J1 ≈ J2
        @test ForwardDiff.gradient(D._ls_lc_logdetΛ, v) == [2.0, 0.0, 2.0]
        @test all(isfinite, ForwardDiff.hessian(x -> sum(D._ls_lc_inv2x2(x)), v))
    end

    @testset "Location-scale joint, compensated and generic paths" begin
        rng = Random.Xoshiro(160203)
        G = 3
        n = 12
        kind = Val(:gamma)
        y = 0.75 .+ 0.5 .* rand(rng, n)
        η = zeros(n); ψ = zeros(n)
        groups = repeat(collect(1:G), inner=4)
        a = 0.01 .* randn(rng, 2G)
        P = spdiagm(0 => fill(20.0, 2G))
        Zη = D._ls_canonical_Zeta(n)
        Zψ = D._ls_canonical_Zpsi(n)
        args = (kind, y, η, ψ, groups)
        f = x -> D._ls_joint(args..., x, P, Zη, Zψ)
        gradient = D._ls_joint_grad(args..., a, P, Zη, Zψ)
        H = D._ls_joint_hess(args..., G, a, P, Zη, Zψ)
        @test isfinite(f(a))
        @test_throws ArgumentError D._ls_joint(kind, y, η, ψ, trues(n), a, P, Zη, Zψ)
        Pmissing = Matrix{Union{Missing,Float64}}(Matrix(P))
        Pmissing[1, 1] = missing
        Zmissing = Matrix{Union{Missing,Float64}}(Zη)
        Zmissing[1, 1] = missing
        @test_throws ArgumentError D._ls_joint(args..., a, Pmissing, Zη, Zψ)
        @test_throws ArgumentError D._ls_joint(args..., a, P, Zmissing, Zψ)
        @test_throws ArgumentError D._ls_joint(args..., a, complex.(Matrix(P)), Zη, Zψ)
        @test D._ls_joint(args..., a, P) == f(a)
        @test D._ls_joint_grad(args..., a, P) == gradient
        @test D._ls_joint_hess(args..., G, a, P) == H
        @test f(a) ≈ D._ls_joint(args..., a, Matrix(P), Zη, Zψ)
        @test gradient ≈ D._ls_joint_grad(args..., a, Matrix(P), Zη, Zψ)
        @test gradient ≈ ForwardDiff.gradient(f, a) atol=1e-9
        @test Matrix(H) ≈ ForwardDiff.hessian(f, a) atol=1e-8
        @test size(H) == (2G, 2G) && issymmetric(H)
        for precision in (P, Matrix(P))
            for fun in (D._ls_joint, D._ls_joint_grad)
                call = (yy, ee, pp, gg, aa, Q, Ze, Zp) -> fun(kind, yy, ee, pp, gg, aa, Q, Ze, Zp)
                for bad in (y[2:end], corrupt(y, NaN), corrupt(y, Inf), Float64[])
                    @test_throws ArgumentError call(bad, η, ψ, groups, a, precision, Zη, Zψ)
                end
                for bad in (η[2:end], corrupt(η, NaN), corrupt(η, -Inf))
                    @test_throws ArgumentError call(y, bad, ψ, groups, a, precision, Zη, Zψ)
                    @test_throws ArgumentError call(y, η, bad, groups, a, precision, Zη, Zψ)
                end
                for bad in (groups[2:end], corrupt(groups, 0), corrupt(groups, G+1), fill(1.5, n))
                    @test_throws ArgumentError call(y, η, ψ, bad, a, precision, Zη, Zψ)
                end
                for bad in (Float64[], a[2:end], [a; 0.0; 0.0], corrupt(a, NaN), corrupt(a, Inf))
                    @test_throws ArgumentError call(y, η, ψ, groups, bad, precision, Zη, Zψ)
                end
                for bad in (ones(n, 1), ones(n, 3), zeros(n-1, 2), corrupt(Zη, NaN), corrupt(Zη, Inf))
                    @test_throws ArgumentError call(y, η, ψ, groups, a, precision, bad, Zψ)
                    @test_throws ArgumentError call(y, η, ψ, groups, a, precision, Zη, bad)
                end
            end
        end
        for bad in (spzeros(6, 5), spzeros(4, 4), spdiagm(0 => fill(NaN, 6)), spdiagm(0 => fill(Inf, 6)), fill(NaN, 6, 6))
            @test_throws ArgumentError D._ls_joint(args..., a, bad, Zη, Zψ)
            @test_throws ArgumentError D._ls_joint_grad(args..., a, bad, Zη, Zψ)
            @test_throws ArgumentError D._ls_joint_hess(args..., G, a, bad, Zη, Zψ)
            @test_throws ArgumentError D._ls_inner_mode(args..., G, bad)
        end
        for badG in (0, -1, G-1, G+1, 1.5)
            @test_throws ArgumentError D._ls_joint_hess(args..., badG, a, P, Zη, Zψ)
            @test_throws ArgumentError D._ls_inner_mode(args..., badG, P)
        end
        @test_throws ArgumentError D._ls_joint_hess(kind, y, η, ψ, corrupt(groups, 0), G, a, P, Zη, Zψ)
        @test_throws ArgumentError D._ls_joint_hess(args..., G, a[2:end], P, Zη, Zψ)
        @test_throws ArgumentError D._ls_joint_hess(args..., G, a, P, Zη, zeros(n, 1))
        @test_throws ArgumentError D._ls_inner_mode(kind, y, η, ψ, corrupt(groups, G+1), G, P)
        @test_throws ArgumentError D._ls_inner_mode(args..., G, P, Zη, corrupt(Zψ, NaN))
        for bad in (a[2:end], [a; 0.0], corrupt(a, Inf), corrupt(a, NaN))
            @test_throws ArgumentError D._ls_inner_mode(args..., G, P; a0=bad)
            @test_throws ArgumentError D._ls_inner_certificate(args..., G, P, Zη, Zψ, bad, 1e-8)
        end
        for it in (0, -1)
            @test_throws ArgumentError D._ls_inner_mode(args..., G, P; maxiter=it)
        end
        step = zeros(2G)
        f0 = f(a)
        polish = (g, s, t, v, w, tol) -> D._ls_inner_rounding_polish(args..., G, P, Zη, Zψ, a, g, s, v, t, w, tol)
        for tol in (0.0, -1.0, NaN, Inf)
            @test_throws ArgumentError D._ls_inner_mode(args..., G, P; tol)
            @test_throws ArgumentError D._ls_inner_certificate(args..., G, P, Zη, Zψ, a, tol)
            @test_throws ArgumentError polish(gradient, step, a, f0, f0, tol)
        end
        @test_throws ArgumentError polish(gradient[2:end], step, a, f0, f0, 1e-9)
        @test_throws ArgumentError polish(gradient, step[2:end], a, f0, f0, 1e-9)
        @test_throws ArgumentError polish(gradient, step, a[2:end], f0, f0, 1e-9)
        @test polish(gradient, step, a, f0, f0, 1e-9) == (nothing, false)
        @test polish(corrupt(gradient, Inf), step, a, f0, f0, 1e-9) == (nothing, false)
        @test polish(gradient, corrupt(step, NaN), a, f0, f0, 1e-9) == (nothing, false)
        @test polish(gradient, step, corrupt(a, Inf), f0, f0, 1e-9) == (nothing, false)
        @test polish(gradient, step, a, NaN, f0, 1e-9) == (nothing, false)
        @test polish(gradient, step, a, f0, Inf, 1e-9) == (nothing, false)
        @test polish(gradient, step, a, missing, f0, 1e-9) == (nothing, false)
        @test polish(gradient, step, fill(missing, length(a)), f0, f0, 1e-9) == (nothing, false)
        start = copy(a)
        mode, ch, ok = D._ls_inner_mode(args..., G, P, Zη, Zψ; a0=start, tol=1e-8, maxiter=40)
        @test start == a
        @test ok && issuccess(ch)
        @test length(mode) == 2G && all(isfinite, mode)
        @test f(mode) <= f(a)
        @test norm(D._ls_joint_grad(args..., mode, P)) <= 1e-8 * (1 + norm(mode))
        for relaxed in (false, true)
            C, certified = D._ls_inner_certificate(args..., G, P, Zη, Zψ, mode, 1e-8; relaxed)
            @test certified && issuccess(C)
        end
        _, initial_ok = D._ls_inner_certificate(args..., G, P, Zη, Zψ, a, 1e-12)
        @test !initial_ok
    end
end

end # module TestW16aQ4RemlBootstrapLocscaleGuards
