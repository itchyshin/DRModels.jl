# Parity and exact dense-MVN verification for bivariate Gaussian q=2 phylogenetic
# coevolution (ML & REML), boundary rank-1 behavior (bx_biv_phylo_q2_s2 / phylo_t2b),
# and ordinary bivariate Gaussian random-intercept fits (`gaussian_bivariate_re.jl`).
using DRModels, Test, DelimitedFiles, LinearAlgebra, ForwardDiff, Optim, Random

function _biv_q2_phylo_t2b_data()
    dir = joinpath(@__DIR__, "fixtures", "q2_phylo_rank1")
    m, h = readdlm(joinpath(dir, "data.csv"), ',', Any; header = true)
    c = Dict(String(h[j]) => m[:, j] for j in eachindex(vec(h)))
    d = (; species = String.(c["species"]), x = Float64.(c["x"]),
         y = Float64.(c["y"]), y2 = Float64.(c["y2"]))
    tree = strip(read(joinpath(dir, "tree.nwk"), String))
    return d, tree
end

function _dense_biv_ml_nll(y1, y2, X, K_obs, θ)
    T = eltype(θ)
    n = length(y1)
    k = size(X, 2)
    b1 = θ[1:k]
    b2 = θ[(k + 1):(2k)]
    s1 = exp(θ[2k + 1])
    s2 = exp(θ[2k + 2])
    ρ  = DRModels.RHO_GUARD * tanh(θ[2k + 3])
    L  = [exp(θ[2k + 4]) zero(T); θ[2k + 5] exp(θ[2k + 6])]
    Σa = L * L'
    Σe = [s1^2 ρ * s1 * s2; ρ * s1 * s2 s2^2]
    V  = kron(Σa, K_obs) + kron(Σe, Matrix{T}(I, n, n))
    r  = vcat(y1, y2) - vcat(X * b1, X * b2)
    ch = cholesky(Symmetric(V))
    return T(0.5) * (2 * n * log(T(2π)) + logdet(ch) + dot(r, ch \ r))
end

function _dense_biv_reml_nll(y1, y2, X, K_obs, φ)
    T = eltype(φ)
    n = length(y1)
    k = size(X, 2)
    X_blk = [X zeros(n, k); zeros(n, k) X]
    s1 = exp(φ[1])
    s2 = exp(φ[2])
    ρ  = DRModels.RHO_GUARD * tanh(φ[3])
    L  = [exp(φ[4]) zero(T); φ[5] exp(φ[6])]
    Σa = L * L'
    Σe = [s1^2 ρ * s1 * s2; ρ * s1 * s2 s2^2]
    V  = kron(Σa, K_obs) + kron(Σe, Matrix{T}(I, n, n))
    chV = cholesky(Symmetric(V))
    ViX = chV \ X_blk
    chX = cholesky(Symmetric(X_blk' * ViX))
    y_vec = vcat(y1, y2)
    β̂ = chX \ (ViX' * y_vec)
    r = y_vec - X_blk * β̂
    ml_nll = T(0.5) * (2 * n * log(T(2π)) + logdet(chV) + dot(r, chV \ r))
    return ml_nll + T(0.5) * logdet(chX) - T(0.5) * size(X_blk, 2) * log(T(2π))
end

@testset "biv_phylo_q2 parity: phylo_t2b rank-1 boundary (ML & REML) vs exact dense MVN" begin
    d, tree = _biv_q2_phylo_t2b_data()
    f = bf(mu1 = @formula(y ~ x + phylo(1 | p | species)),
           mu2 = @formula(y2 ~ x + phylo(1 | p | species)),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           rho12 = @formula(rho12 ~ 1))

    fit = drm(f, Gaussian(); data = d, tree = tree, method = :ML)
    re = fit.ranef
    prob = re.prob
    Qinv = inv(Matrix(re.Q_cond))
    n = length(d.y)
    K_obs = [Qinv[prob.leaf_node[i], prob.leaf_node[j]] for i in 1:n, j in 1:n]
    X = prob.X
    dnll(θ) = _dense_biv_ml_nll(d.y, d.y2, X, K_obs, θ)

    # Sparse whitened marginal matches independent dense MVN marginal to machine precision
    @test isapprox(fit.nll(fit.theta), dnll(fit.theta); atol = 1e-10)
    @test isapprox(loglikelihood(fit), -dnll(fit.theta); atol = 1e-10)

    # Exact global optimum on the rank-1 boundary
    res_opt = Optim.optimize(dnll, copy(fit.theta), Optim.BFGS(),
                             Optim.Options(g_tol = 1e-11, iterations = 500);
                             autodiff = :forward)
    θ_star = Optim.minimizer(res_opt)
    @test isapprox(loglikelihood(fit), -dnll(θ_star); atol = 1e-6)
    @test maximum(abs, ForwardDiff.gradient(dnll, fit.theta)) < 1e-5

    # Honest boundary detection: rank-1 Sigma_a (cor -> 1), flat logL22 coordinate gets NaN SE,
    # while active coordinates 1:9 match exact dense MVN observed information
    @test convergence_status(fit) === :boundary
    Σa = fit.ranef.Sigma_a
    @test Σa[1, 2] / sqrt(Σa[1, 1] * Σa[2, 2]) > 0.999999
    se_fit = stderror(fit)
    @test isnan(se_fit[10])
    H_exact = ForwardDiff.hessian(dnll, fit.theta)
    se_exact_active = sqrt.(diag(inv(Symmetric(H_exact[1:9, 1:9]))))
    @test all(isfinite, se_fit[1:9])
    # Julia 1.10 stops slightly earlier along the flat rank-1 log(L22) ridge (max rel ~6.1e-5 vs ~1.1e-5 on 1.12).
    @test maximum(abs.(se_fit[1:9] .- se_exact_active) ./ se_exact_active) < 1e-4

    # REML on phylo_t2b: exact dense MVN REML agreement
    fr = drm(f, Gaussian(); data = d, tree = tree, method = :REML)
    dreml(φ) = _dense_biv_reml_nll(d.y, d.y2, X, K_obs, φ)
    φ_reml = fr.theta[5:10]
    @test fr.converged
    @test isapprox(loglikelihood(fr), -dreml(φ_reml); atol = 1e-10)
    # On the rank-1 boundary, #1785's covariance variance floor stops REML at ||∇||_∞ ≈ 3.8e-5
    # while loglikelihood matches exact dense MVN to < 1e-10.
    @test maximum(abs, ForwardDiff.gradient(dreml, φ_reml)) < 1e-4

    fr_direct = DRModels.fit_coevolution_q2_reml(prob, re.Q_cond)
    @test fr_direct.converged
    @test fr_direct.status === :converged
    @test isapprox(fr_direct.reml_loglik, loglikelihood(fr); atol = 1e-7)
end

@testset "biv_phylo_q2 parity: interior optimum (ML & REML) vs exact dense MVN" begin
    d0, tree = _biv_q2_phylo_t2b_data()
    phy = DRModels._as_augmented_phy(tree)
    Q_cond, leaf_pos, _ = DRModels.augmented_tree_precision(phy)
    Qinv = inv(Matrix(Q_cond))
    sp = DRModels._phylo_species_index(phy, d0.species)
    n = length(d0.y)
    K_tips = [Qinv[leaf_pos[i], leaf_pos[j]] for i in 1:phy.n_leaves, j in 1:phy.n_leaves]
    K_obs = [K_tips[sp[i], sp[j]] for i in 1:n, j in 1:n]
    X = hcat(ones(n), d0.x)

    rng = Xoshiro(20261227)
    Σa_true = [0.8 0.35; 0.35 0.6]
    Σe_true = [0.5 0.15; 0.15 0.4]
    U_tips = cholesky(Symmetric(K_tips)).L * randn(rng, phy.n_leaves, 2) * cholesky(Symmetric(Σa_true)).L'
    E_obs = randn(rng, n, 2) * cholesky(Symmetric(Σe_true)).L'
    y1 = 1.0 .+ 0.5 .* d0.x .+ [U_tips[sp[i], 1] for i in 1:n] .+ E_obs[:, 1]
    y2 = -0.5 .- 0.3 .* d0.x .+ [U_tips[sp[i], 2] for i in 1:n] .+ E_obs[:, 2]
    d = (; species = d0.species, x = d0.x, y = y1, y2 = y2)

    f = bf(mu1 = @formula(y ~ x + phylo(1 | p | species)),
           mu2 = @formula(y2 ~ x + phylo(1 | p | species)),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           rho12 = @formula(rho12 ~ 1))

    fit_ml = drm(f, Gaussian(); data = d, tree = tree, method = :ML)
    dnll(θ) = _dense_biv_ml_nll(y1, y2, X, K_obs, θ)
    @test fit_ml.converged
    @test convergence_status(fit_ml) === :converged
    @test isapprox(loglikelihood(fit_ml), -dnll(fit_ml.theta); atol = 1e-10)
    @test maximum(abs, ForwardDiff.gradient(dnll, fit_ml.theta)) < 1e-4
    H_exact = ForwardDiff.hessian(dnll, fit_ml.theta)
    se_exact = sqrt.(diag(inv(Symmetric(H_exact))))
    @test all(isfinite, stderror(fit_ml))
    @test maximum(abs.(stderror(fit_ml) .- se_exact) ./ se_exact) < 5e-4

    fit_reml = drm(f, Gaussian(); data = d, tree = tree, method = :REML)
    dreml(φ) = _dense_biv_reml_nll(y1, y2, X, K_obs, φ)
    @test fit_reml.converged
    @test isapprox(loglikelihood(fit_reml), -dreml(fit_reml.theta[5:10]); atol = 1e-10)
    @test maximum(abs, ForwardDiff.gradient(dreml, fit_reml.theta[5:10])) < 1e-4

    prob, Q = make_coevo_problem(phy, hcat(y1, y2), X; species = sp)
    fr_direct = DRModels.fit_coevolution_q2_reml(prob, Q)
    @test fr_direct.converged
    @test fr_direct.status === :converged
end

@testset "biv_phylo_q2 boundary & overflow guards (coevolution_q & reml_q2)" begin
    d, tree = _biv_q2_phylo_t2b_data()
    f = bf(mu1 = @formula(y ~ x + phylo(1 | p | species)),
           mu2 = @formula(y2 ~ x + phylo(1 | p | species)),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           rho12 = @formula(rho12 ~ 1))
    fit = drm(f, Gaussian(); data = d, tree = tree, method = :ML)
    re = fit.ranef
    prob = re.prob
    Qinv = inv(Matrix(re.Q_cond))
    n = length(d.y)
    K_obs = [Qinv[prob.leaf_node[i], prob.leaf_node[j]] for i in 1:n, j in 1:n]
    dnll(θ) = _dense_biv_ml_nll(d.y, d.y2, prob.X, K_obs, θ)

    # Exact rank-1 underflow (exp(-800) == 0.0) and overflow-inverse (logL22 = -400)
    # must evaluate finite and match dense rank-1 MVN without throwing SingularException
    for l22 in (-400.0, -800.0)
        θ_b = copy(fit.theta)
        θ_b[10] = l22
        v_sparse = fit.nll(θ_b)
        v_dense = dnll(θ_b)
        @test isfinite(v_sparse)
        @test isapprox(v_sparse, v_dense; atol = 1e-10)

        β = hcat(θ_b[1:2], θ_b[3:4])
        chΛ = DRModels.lc_to_chol(θ_b[8:10], 2)
        s1 = exp(θ_b[5]); s2 = exp(θ_b[6]); ρ = DRModels.RHO_GUARD * tanh(θ_b[7])
        D = Matrix(Symmetric([s1^2 ρ * s1 * s2; ρ * s1 * s2 s2^2]))
        ℓ, û, chH, P = coevo_marginal_cov(prob, re.Q_cond, β, chΛ, D)
        @test isfinite(ℓ)
        @test isapprox(-ℓ, v_dense; atol = 1e-10)
        @test all(isfinite, û)
        @test P === nothing
    end

    # Overflowing residual log-SD in q2 REML must return -Inf / ok=false, not throw ArgumentError
    phy_small = augmented_phy("((A:1,B:1):1,(C:1,D:1):1);")
    prob_s, Q_s = make_coevo_problem(phy_small, [1.0 2.0; 1.5 2.5; 0.5 1.0; 2.0 3.0], ones(4, 1))
    Λ_s, D_inf, chΛ_s = DRModels._q2_reml_unpack_phi([0.0, 0.0, 0.0, 400.0, 0.0, 0.0])
    rv, _, _ = DRModels._q2_reml_ll(prob_s, Q_s, Λ_s, D_inf, chΛ_s, zeros(1, 2))
    @test rv == -Inf
    prof = DRModels._q2_profile_and_schur(prob_s, Q_s, chΛ_s, D_inf, zeros(1, 2))
    @test !prof.ok
end

@testset "gaussian_bivariate_re parity: ordinary (1|p|g) ML & REML vs exact dense MVN" begin
    rng = Xoshiro(20261228)
    G = 20
    nrep = 6
    n = G * nrep
    grp = repeat(["g$i" for i in 1:G], inner = nrep)
    x = randn(rng, n)
    Σg = [0.6 0.25; 0.25 0.5]
    Σe = [0.4 -0.1; -0.1 0.35]
    U = randn(rng, G, 2) * cholesky(Symmetric(Σg)).L'
    E = randn(rng, n, 2) * cholesky(Symmetric(Σe)).L'
    gidx = repeat(1:G, inner = nrep)
    y1 = 0.5 .+ 0.7 .* x .+ U[gidx, 1] .+ E[:, 1]
    y2 = -0.3 .- 0.4 .* x .+ U[gidx, 2] .+ E[:, 2]
    d = (; g = grp, x = x, y1 = y1, y2 = y2)
    X = hcat(ones(n), x)
    K_ord = [gidx[i] == gidx[j] ? 1.0 : 0.0 for i in 1:n, j in 1:n]

    f = bf(mu1 = @formula(y1 ~ x + (1 | p | g)),
           mu2 = @formula(y2 ~ x + (1 | p | g)),
           sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
           rho12 = @formula(rho12 ~ 1))

    fit_ml = drm(f, Gaussian(); data = d, method = :ML)
    dnll(θ) = _dense_biv_ml_nll(y1, y2, X, K_ord, θ)
    @test fit_ml.converged
    @test convergence_status(fit_ml) === :converged
    @test isapprox(loglikelihood(fit_ml), -dnll(fit_ml.theta); atol = 1e-11)
    @test maximum(abs, ForwardDiff.gradient(dnll, fit_ml.theta)) < 1e-7
    se_ml_exact = sqrt.(diag(inv(Symmetric(ForwardDiff.hessian(dnll, fit_ml.theta)))))
    @test maximum(abs.(stderror(fit_ml) .- se_ml_exact) ./ se_ml_exact) < 1e-10

    fit_reml = drm(f, Gaussian(); data = d, method = :REML)
    dreml(φ) = _dense_biv_reml_nll(y1, y2, X, K_ord, φ)
    @test fit_reml.converged
    @test convergence_status(fit_reml) === :converged
    @test isapprox(loglikelihood(fit_reml), -dreml(fit_reml.theta[5:10]); atol = 1e-11)
    @test maximum(abs, ForwardDiff.gradient(dreml, fit_reml.theta[5:10])) < 1e-7
end
