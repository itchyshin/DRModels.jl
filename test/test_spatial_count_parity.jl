# Parity, optimality, and boundary verification for structured spatial count
# Laplace fits (Poisson and NegBinomial2):
#   1. `sp_poisson_s2` (spatial_c2 fixture): full fit with SEs, analytic gradient
#      norm, and independent high-precision Hessian SE verification.
#   2. `_poisson_laplace_polish` warm-start noise resilience and non-uphill FD
#      fallback guard (fixing flat-direction Poisson spatial regressions where
#      inner-Newton logdet jitter caused the analytic polish to be discarded in
#      favor of an uphill FD fallback).
#   3. `sp_nbinom2`: interior spatial NB2 parity & gradient optimality, flat-
#      intercept NB2 spatial polish, and honest zero-SD boundary behavior.
using DRModels, Test, DelimitedFiles, LinearAlgebra, Random, Statistics, Distributions

@testset "sp_poisson_s2: full parity, gradient optimality, and high-precision SEs" begin
    dir = joinpath(@__DIR__, "parity", "fixtures", "spatial-poisson-polish")
    rows = [split(l, ",") for l in readlines(joinpath(dir, "data.csv"))[2:end]]
    d = (site = String[r[1] for r in rows],
         x = [parse(Float64, r[2]) for r in rows],
         ypo = [parse(Float64, r[3]) for r in rows])
    cr = [split(l, ",") for l in readlines(joinpath(dir, "coords.csv"))[2:end]]
    coords = Matrix{Float64}(reduce(hcat, [parse.(Float64, r[2:3]) for r in cr])')
    ids = String[r[1] for r in cr]

    fit = drm(bf(@formula(ypo ~ x + spatial(1 | site))), Poisson();
              data = d, coords = coords, ids = ids, se = true)
    @test is_converged(fit)
    @test loglik(fit) ≈ -315.694943976586 atol = 1e-10
    @test coef(fit)[1] ≈ -0.126841594421 rtol = 1e-6
    @test coef(fit)[2] ≈ 0.390104815863 rtol = 1e-6
    @test exp(coef(fit)[3]) ≈ 1.18069649 rtol = 1e-6

    g = zeros(length(fit.theta))
    fit.nllgrad(g, fit.theta)
    @test norm(g, Inf) < 1e-8

    # Independent high-precision Hessian SE check (newton_tol = 1e-13)
    _, G = DRModels._group_index(d.site)
    C = DRModels._spatial_covariance_from_coords(:site, G, coords, nothing)
    Q, leaf_node = DRModels._general_cov_setup(C, d.site; normalize = true)
    Xμ = hcat(ones(length(d.x)), d.x)
    lf = [DRModels._logfactorial(round(Int, yi)) for yi in d.ypo]
    logdetQ = logdet(cholesky(Symmetric(Q)))
    function hi_grad(θ)
        _, gg, _, ok = DRModels._poisson_phylo_laplace_fg(
            d.ypo, Xμ, leaf_node, Q, logdetQ, lf, θ;
            grad = true, b0 = zeros(G), newton_tol = 1e-13, newton_maxiter = 100
        )
        @assert ok
        return gg
    end
    H = zeros(3, 3)
    h = 1e-6
    for j in 1:3
        tp = copy(fit.theta); tp[j] += h
        tm = copy(fit.theta); tm[j] -= h
        H[:, j] = (hi_grad(tp) - hi_grad(tm)) / (2h)
    end
    H = 0.5 * (H + H')
    @test all(>(0), eigvals(Symmetric(H)))
    se_ref = sqrt.(diag(inv(Symmetric(H))))
    @test stderror(fit) ≈ se_ref rtol = 1e-6
end

@testset "_poisson_laplace_polish: noise-band gradient acceptance and non-uphill FD guard" begin
    Optim = DRModels.Optim
    # Case 1: inner-mode noise makes `f_rp` slightly higher (~1e-10) than stale `f_fast`,
    # while `rp` genuinely drives the analytic gradient to zero. Must keep `rp` and never
    # let a noisy FD fallback degrade the solution.
    a = [0.5, -1.2]
    calls = Ref(0)
    nll_noisy(θ) = begin
        calls[] += 1
        # Simulate tiny positive bias on later evaluations (as warm-start logdet jitter does)
        sum(abs2, θ .- a) + (calls[] > 10 ? 1e-10 : 0.0)
    end
    grad_exact!(G, θ) = (G .= 2 .* (θ .- a); G)
    res_fast = Optim.optimize(nll_noisy, zeros(2), Optim.LBFGS(), Optim.Options(iterations = 1))
    # Force a tight start near `a` where f(θp) is already ~1e-12 from optimum
    θ_near = a .+ [1e-6, -1e-6]
    res_near = Optim.optimize(θ -> sum(abs2, θ .- a), θ_near, Optim.LBFGS(), Optim.Options(iterations = 0))
    res_kept = DRModels._poisson_laplace_polish(
        θ -> sum(abs2, θ .- a) + 1e-10, grad_exact!, res_near, 1e-8, 15
    )
    g_kept = zeros(2); grad_exact!(g_kept, Optim.minimizer(res_kept))
    @test norm(g_kept, Inf) < 1e-8

    # Case 2: analytic polish throws AND FD polish walks uphill on noisy objective -> keep res_fast
    res_base = Optim.optimize(θ -> sum(abs2, θ .- a), a, Optim.LBFGS(), Optim.Options(iterations = 0))
    bad!(G, θ) = throw(ErrorException("analytic failure"))
    uphill_nll(θ) = sum(abs2, θ .- a) + 1e-3
    res_safe = DRModels._poisson_laplace_polish(uphill_nll, bad!, res_base, 1e-8, 15)
    @test res_safe === res_base
end

@testset "Poisson & NB2 spatial flat-intercept optimality (regression pin)" begin
    function make_flat_spatial(seed; sd_true = 1.5, r_true = 5.0)
        rng = MersenneTwister(seed)
        G = 50; m = 4
        pos = hcat(rand(rng, G) .* 20.0, rand(rng, G) .* 15.0)
        Ds = [hypot(pos[i, 1] - pos[j, 1], pos[i, 2] - pos[j, 2]) for i in 1:G, j in 1:G]
        med = median([Ds[i, j] for i in 1:G for j in (i + 1):G if Ds[i, j] > 0])
        Ks = exp.(-Ds ./ (1.5 * med)) + 1e-6 * I
        u = sd_true .* (cholesky(Symmetric(Ks)).L * randn(rng, G))
        sites = ["s$(lpad(i, 2, '0'))" for i in 1:G]
        site = repeat(sites, inner = m); gidx = repeat(1:G, inner = m); n = length(site)
        x = randn(rng, n) .* 1.1
        μ = exp.(0.2 .+ 0.3 .* x .+ u[gidx])
        ypo = Float64.([rand(rng, Distributions.Poisson(μi)) for μi in μ])
        ynb = Float64.([rand(rng, Distributions.NegativeBinomial(r_true, r_true / (r_true + μi))) for μi in μ])
        return (; ypo, ynb, x, site), pos, sites
    end

    # Poisson flat-intercept seed where unguarded FD fallback previously walked uphill to
    # ‖g‖∞ = 6.5e-5 and shifted coef by 7.3e-4.
    d_p, pos_p, sites_p = make_flat_spatial(20270026)
    fit_p = drm(bf(@formula(ypo ~ x + spatial(1 | site))), Poisson();
                data = d_p, coords = pos_p, ids = sites_p, se = false)
    gp = zeros(length(fit_p.theta))
    fit_p.nllgrad(gp, fit_p.theta)
    @test is_converged(fit_p)
    @test norm(gp, Inf) < 1e-6

    # NB2 flat-intercept seed where polish_iterations = 0 previously stopped at ‖g‖∞ = 4.0e-5.
    d_n, pos_n, sites_n = make_flat_spatial(20270034; r_true = 5.0)
    fit_n = drm(bf(@formula(ynb ~ x + spatial(1 | site)), @formula(sigma ~ 1)), NegBinomial2();
                data = d_n, coords = pos_n, ids = sites_n, se = false)
    gn = zeros(length(fit_n.theta))
    fit_n.nllgrad(gn, fit_n.theta)
    @test is_converged(fit_n)
    @test norm(gn, Inf) < 1e-6
end

@testset "sp_nbinom2: tight interior parity and honest zero-SD boundary behavior" begin
    # Interior fixture (parity_1205_sp_nbinom2): tight logLik and analytic gradient optimality
    dir = joinpath(@__DIR__, "fixtures", "parity_1205_sp_nbinom2")
    m, h = readdlm(joinpath(dir, "data.csv"), ',', Any; header = true)
    h = String.(vec(h)); col(n) = m[:, findfirst(==(n), h)]
    d = (; ynb = Float64.(col("ynb")), x = Float64.(col("x")), site = String.(col("site")))
    cm = readdlm(joinpath(dir, "coords.csv"), ',', Any; skipstart = 1)
    coords = Dict(String(cm[i, 1]) => [Float64(cm[i, 2]), Float64(cm[i, 3])] for i in 1:size(cm, 1))

    fit = drm(bf(@formula(ynb ~ x + spatial(1 | site)), @formula(sigma ~ 1)), NegBinomial2();
              data = d, coords = coords, se = true)
    @test is_converged(fit)
    @test loglik(fit) ≈ -367.252458365254 atol = 1e-10
    @test coef(fit)[1] ≈ -0.416592224876462 rtol = 1e-8
    @test coef(fit)[2] ≈ 0.510961246973228 rtol = 1e-8
    @test coef(fit)[3] ≈ -0.583320483745631 rtol = 1e-8
    @test exp(coef(fit)[4]) ≈ 0.925252766503937 rtol = 1e-6
    g = zeros(length(fit.theta))
    fit.nllgrad(g, fit.theta)
    @test norm(g, Inf) < 1e-8

    # Zero-SD boundary fixture (mirrors spatial.csv: 40 sites x 3 rows, size = 2, true SD = 0):
    # must stay honest at the clamp boundary (never report fake convergence).
    rng = MersenneTwister(20260021)
    G = 40; m_rep = 3
    pos = hcat(rand(rng, G) .* 20.0, rand(rng, G) .* 15.0)
    sites = ["p$(lpad(i, 2, '0'))" for i in 1:G]
    site = repeat(sites, inner = m_rep); n = length(site)
    x = randn(rng, n) .* 1.1 .+ 0.2
    μ = exp.(0.4 .+ 0.3 .* x)
    ynb = Float64.([rand(rng, Distributions.NegativeBinomial(2.0, 2.0 / (2.0 + μi))) for μi in μ])
    fit_bdry = drm(bf(@formula(ynb ~ x + spatial(1 | site)), @formula(sigma ~ 1)), NegBinomial2();
                   data = (; ynb, x, site), coords = pos, ids = sites, se = false)
    @test !is_converged(fit_bdry)
    @test coef(fit_bdry)[4] <= -8.0
    @test isfinite(loglik(fit_bdry))
end
