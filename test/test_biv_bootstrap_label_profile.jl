# Three faults left open by the two-response REML work (refs #2065):
# (a) `bootstrap_result` stopped on a bivariate fit with one structured intercept on mu1 and mu2;
# (b) `convergence_status` read `:degenerate` when the two responses were in very different units;
# (c) a profile end of `rho12` stopped early when a group log SD had run down to its floor.
using DRModels, Test, LinearAlgebra, StableRNGs
using Random: MersenneTwister

const _BLP_S1 = @formula(sigma1 ~ 1)
const _BLP_S2 = @formula(sigma2 ~ 1)
const _BLP_R = @formula(rho12 ~ 1)
const _BLP_K = [0.5^abs(i - j) for i in 1:16, j in 1:16]
const _BLP_RELMAT = bf(mu1 = @formula(y1 ~ x + relmat(1 | g)), mu2 = @formula(y2 ~ x + relmat(1 | g)),
                       sigma1 = _BLP_S1, sigma2 = _BLP_S2, rho12 = _BLP_R)

function _blp_data(seed; m = 5)
    rng = StableRNG(seed)
    g = repeat(1:16; inner = m)
    n = length(g)
    L = cholesky(_BLP_K).L
    a = L * randn(rng, 16)
    b = 0.5 .* a .+ 0.8 .* (L * randn(rng, 16))
    x = randn(rng, n)
    return (; y1 = 1 .+ 0.5 .* x .+ a[g] .+ 0.5 .* randn(rng, n),
            y2 = 2 .- 0.3 .* x .+ b[g] .+ 0.5 .* randn(rng, n), x, g)
end

@testset "bootstrap of a bivariate fit with one structured intercept" begin
    dat = _blp_data(1)
    tree = random_balanced_tree(16; branch_length = 0.3)
    f_phylo = bf(mu1 = @formula(y1 ~ x + phylo(1 | g)), mu2 = @formula(y2 ~ x + phylo(1 | g)),
                 sigma1 = _BLP_S1, sigma2 = _BLP_S2, rho12 = _BLP_R)
    f_animal = bf(mu1 = @formula(y1 ~ x + animal(1 | g)), mu2 = @formula(y2 ~ x + animal(1 | g)),
                  sigma1 = _BLP_S1, sigma2 = _BLP_S2, rho12 = _BLP_R)
    f_spatial = bf(mu1 = @formula(y1 ~ x + spatial(1 | g)), mu2 = @formula(y2 ~ x + spatial(1 | g)),
                   sigma1 = _BLP_S1, sigma2 = _BLP_S2, rho12 = _BLP_R)
    boot(fit; data = dat, B = 40) = bootstrap_result(fit; data, B, rng = MersenneTwister(2))
    results = Dict{Symbol,Any}()
    for (kind, f, kw) in ((:phylo, f_phylo, (; tree)), (:relmat, _BLP_RELMAT, (; K = _BLP_K)),
                          (:animal, f_animal, (; A = _BLP_K)),
                          (:spatial, f_spatial, (; coords = collect(1.0:16))))
        fit = drm(f, Gaussian(); data = dat, method = :REML, kw...)
        r = results[kind] = boot(fit)
        @test r.used == 40 && r.status == "bootstrap"
        @test [q.param for q in r.summary] == [:sd_mu1, :sd_mu2]
        @test [q.param for q in r.cor_summary] == [:cor_mu1_mu2]
        @test [q.param for q in r.coef_summary] == [:mu1, :mu1, :mu2, :mu2, :sigma1, :sigma2, :rho12]
        @test [q.estimate for q in r.summary] ≈ sqrt.(diag(fit.ranef.Sigma_a))
        @test [q.estimate for q in r.coef_summary] ≈ coef(fit)[1:7]
        @test all(q -> q.lower < q.estimate < q.upper, vcat(r.summary, r.cor_summary, r.coef_summary))
        # The spread of a mean slope carries no group term to speak of: it must agree with the
        # Wald standard error. A collapsed (conditional) draw would shrink the intercept and SD rows.
        se = stderror(fit)
        @test r.coef_summary[2].std_error ≈ se[2] rtol = 0.4
        @test r.coef_summary[1].std_error ≈ se[1] rtol = 0.4
    end
    # one covariance, two names
    @test results[:relmat].draws ≈ results[:animal].draws rtol = 1e-6

    # ML, and rows with a missing response, which `drm` drops
    miss = merge(dat, (; y1 = [i in (3, 20) ? missing : v for (i, v) in enumerate(dat.y1)]))
    fit = @test_logs (:warn,) match_mode = :any drm(_BLP_RELMAT, Gaussian(); data = miss, K = _BLP_K)
    r = boot(fit; data = miss, B = 12)
    @test r.used == 12 && all(isfinite, r.draws)
    @test_throws ArgumentError boot(fit; B = 12)    # another table: 80 rows, not 78
end

@testset "convergence_status does not depend on the units of the two responses" begin
    f_resid = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x),
                 sigma1 = _BLP_S1, sigma2 = _BLP_S2, rho12 = _BLP_R)
    for (f, kw) in ((_BLP_RELMAT, (; K = _BLP_K)), (f_resid, (;))), seed in 1:6
        dat = _blp_data(seed)
        far = merge(dat, (; y1 = dat.y1 .* 10^-4.5, y2 = dat.y2 .* 10^4.5))
        @test convergence_status(drm(f, Gaussian(); data = far, method = :REML, kw...)) ===
              convergence_status(drm(f, Gaussian(); data = dat, method = :REML, kw...)) === :converged
    end
end

@testset "rho12 profile ends when a group log SD reaches its floor" begin
    f = bf(mu1 = @formula(y1 ~ x + (1 | p | g)), mu2 = @formula(y2 ~ x + (1 | p | g)),
           sigma1 = _BLP_S1, sigma2 = _BLP_S2, rho12 = _BLP_R)
    free = [1:6; 8:10]
    # Ends that stopped early before the fix: by 0.007, 0.011 and 0.006.
    for (seed, method) in ((28, :ML), (59, :ML), (12, :REML))
        rng = StableRNG(seed)
        g = repeat(1:12; inner = 5)
        x = randn(rng, 60)
        u = randn(rng, 12)
        dat = (; y1 = 0.7 .* u[g] .+ randn(rng, 60),
               y2 = u[g] .+ 0.3 .* randn(rng, 12)[g] .+ randn(rng, 60), x, g)
        fit = drm(f, Gaussian(); data = dat, method)
        ci = only(profile_result(fit; parm = [:rho12]).ci)
        for rho in (ci.lower, ci.upper)
            constrained = function (z)
                θ = zeros(eltype(z), 10)
                θ[free] = z
                θ[7] = rho
                return fit.nll(θ)
            end
            best = minimum((-3.0, -1.0, 0.0)) do logsd    # starts away from the floor
                z = fit.theta[free]
                z[9] = logsd
                DRModels.Optim.minimum(DRModels.Optim.optimize(
                    constrained, z, DRModels.Optim.BFGS(), DRModels.Optim.Options(g_tol = 1e-8);
                    autodiff = :forward))
            end
            @test 2 * (best - fit.nll(fit.theta)) ≈ 3.841458820694124 atol = 1e-4
        end
    end
end

@testset "phylo profile searches finish when the group SD is near zero" begin
    # Each of these searches failed before (`endpoint_failed`), so `confint` refused the fit:
    # 26, 81, 110 on a mean (the nuisance solve crept along the flat SD direction), 60 on the
    # upper SD end (the first step overshot), 19 on the lower SD end (a zero SD called a failure).
    tree = random_balanced_tree(32; branch_length = 0.2)
    L = cholesky(Symmetric(Matrix(sigma_phy_dense(tree; σ²_phy = 1.0)))).L
    g = repeat(1:32; inner = 3)
    f = bf(@formula(y ~ x + phylo(1 | g)), @formula(sigma ~ 1))
    for (seed, method) in ((26, :ML), (81, :ML), (110, :REML), (60, :ML), (19, :ML))
        rng = StableRNG(seed)
        x = randn(rng, 96)
        y = 1 .+ 0.5 .* x .+ 0.4 .* (L * randn(rng, 32))[g] .+ 0.8 .* randn(rng, 96)
        fit = drm(f, Gaussian(); data = (; y, x, g), tree, method)
        r = profile_result(fit)
        @test !any(s -> s.lower_endpoint_failed || s.upper_endpoint_failed, r.stats)
        @test all(q -> isfinite(q.lower) && isfinite(q.upper) && q.lower <= q.estimate < q.upper, r.ci)
        @test last(r.ci).scale === :sd && last(r.ci).lower == 0.0
        # An independent many-start minimum at each finite end reaches the 95% cut-off.
        θ̂ = fit.theta
        for (k, q) in enumerate(r.ci), stop in (q.lower, q.upper)
            stop == 0.0 && q.scale === :sd && continue
            v = q.scale === :sd ? log(stop) : stop
            free = setdiff(1:4, k)
            full(u) = (θ = zeros(4); θ[k] = v; θ[free] = u; θ)
            grad!(G, u) = (g4 = zeros(4); fit.nllgrad(g4, full(u)); G .= g4[free]; G)
            best = minimum(k == 4 ? (0.0,) : (-20.0, -3.0, -1.0, 0.0)) do logsd
                u = θ̂[free]
                k == 4 || (u[3] = logsd)
                obj = DRModels.Optim.OnceDifferentiable(u -> fit.nll(full(u)), grad!, u)
                DRModels.Optim.minimum(DRModels.Optim.optimize(obj, u, DRModels.Optim.LBFGS(),
                    DRModels.Optim.Options(g_tol = 1e-7, iterations = 500)))
            end
            @test 2 * (best - fit.nll(θ̂)) ≈ 3.841458820694124 atol = 1e-4
        end
    end
end
