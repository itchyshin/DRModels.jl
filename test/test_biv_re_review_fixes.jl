# Bivariate Gaussian with an ordinary random intercept pair `(1 | p | g)` on mu1 and mu2:
# the findings of the review of 30 November 2026 (PR 1320), and the post-fit functions of the route.
#
#   1. a REML fit is judged on the restricted objective it minimised, not on the ML score;
#   2. a start that ends on the rejection value 1e18 is never returned as the fit;
#   3. one row per group is refused unless two of sigma1, sigma2, rho12 change over rows (not identified);
#   4. `simulate(fit; data)` and the bootstrap refuse rows that are not the fitted rows in order;
#   5. (large response shifts and the REML final sum have their own files:
#      test_biv_re_offset.jl and test_biv_re_reml_final_sum.jl).
#
# Then: fitted, residuals, predict, simulate, ranef, vc, bootstrap and the R bridge each either
# include the group effects or refuse by name.
include(joinpath(@__DIR__, "biv_ordinary_re_helpers.jl"))
using Random, Statistics

_rf_quiet(f) = with_logger(f, NullLogger())

@testset "bivariate (1|p|g): REML status reads the restricted objective (finding 1)" begin
    for file in ("interior_unbal.csv", "interior_bal.csv")
        d = _bre_data(file)
        fit = _rf_quiet(() -> drm(_BRE_F0, Gaussian(); data = d, method = :REML))
        @test fit.converged
        @test DRModels.convergence_status(fit) === :converged      # was :not_converged
        @test DRModels.is_converged(fit)
        @test all(isfinite, fit.vcov)
        # the stored objective: calling it gives the ML objective (profile code), its `.objective`
        # the restricted one, and the restricted score is zero at the fit
        @test fit.nll isa DRModels._FitObjectiveGradient
        @test fit.nll(fit.theta) ≈ -fit.ml_loglik atol = 1e-8
        @test fit.nll.objective(fit.theta) ≈ -fit.reml_loglik atol = 1e-8
        g = DRModels._fit_objective_gradient(fit)
        @test g[1:4] == zeros(4)                                    # the profiled mean coefficients
        @test maximum(abs, g) < 1e-3
        # the ML score at the REML fit is not zero, which is what the status used to read
        gml = ForwardDiff.gradient(fit.nll, fit.theta)
        @test maximum(abs, gml) > 0.1
        # an ML fit keeps the plain closure
        fml = _rf_quiet(() -> drm(_BRE_F0, Gaussian(); data = d, method = :ML))
        @test !(fml.nll isa DRModels._FitObjectiveGradient)
        @test DRModels.convergence_status(fml) === :converged
    end
end

@testset "bivariate (1|p|g): a rejected endpoint is never the fit (finding 2)" begin
    best_start = DRModels._biv_re_best_start
    @test DRModels._BIV_RE_REJECT == 1e18
    x0 = vcat([0.3, -0.2], DRModels.cov_to_lc(Matrix(Symmetric([0.25 0.02; 0.02 0.25]))))
    opt(obj; iterations = 1000) = x -> DRModels.Optim.optimize(obj, x, DRModels.Optim.LBFGS(),
        DRModels.Optim.Options(g_tol = 1e-8, iterations = iterations); autodiff = :forward)
    val(obj, r) = obj(DRModels.Optim.minimizer(r))
    # The objective refuses (flat 1e18) every point whose last coordinate, log L22, is above -2. The
    # default start (log L22 = -0.69) sits there; Optim stops at once on the zero gradient and calls
    # it converged. The two extra starts (log L22 = -3.57) are valid.
    # (quartic wells, so that one iteration does not reach the minimum)
    quad(x) = sum(abs2, x[1:(end-2)]) + (x[end-1] - 1)^4 + (x[end] + 4)^4
    obj(x) = x[end] > -2 ? oftype(quad(x), 1e18) : quad(x)
    r0 = opt(obj)(x0)
    @test DRModels.Optim.converged(r0) && val(obj, r0) == 1e18          # the premise
    # a. extra starts that converged: one of them is returned
    r = best_start(opt(obj), obj, x0)
    @test val(obj, r) < 1e-6
    # b. extra starts that did not converge (one iteration): still returned in place of the 1e18
    #    endpoint (before the fix the default result at 1e18 was returned)
    short(x) = x == x0 ? opt(obj)(x) : opt(obj; iterations = 1)(x)
    r = best_start(short, obj, x0)
    @test !DRModels.Optim.converged(r)
    @test val(obj, r) < 1e17
    # c. the default start throws, one extra start ends converged on 1e18 and the other is valid but
    #    not converged: the valid one is returned (before the fix the 1e18 endpoint won)
    obj2(x) = x[end-1] < 0 ? oftype(quad(x), 1e18) : quad(x)      # refuses the -0.99 start
    mixed(x) = x == x0 ? throw(DomainError(-1.0, "log")) : x[end-1] < 0 ? opt(obj2)(x) : opt(obj2; iterations = 1)(x)
    r = best_start(mixed, obj2, x0)
    @test val(obj2, r) < 1e17
    @test DRModels.Optim.minimizer(r)[end-1] > 0
    # d. every start ends on a rejected point: an error, not a fit at 1e18
    flat(x) = oftype(sum(x), 1e18)
    err = try best_start(opt(flat), flat, x0); nothing catch e; e end
    @test err isa ArgumentError
    @test occursin("no usable optimum", err.msg)
    # e. the default start throws and the others are rejected: the default start's error, as before
    @test_throws DomainError best_start(x -> x == x0 ? throw(DomainError(-1.0, "first")) : opt(flat)(x), flat, x0)
end

@testset "bivariate (1|p|g): one row per group with a constant residual covariance is refused (finding 3)" begin
    rng = MersenneTwister(31)
    G = 60
    x1 = randn(rng, G); x2 = randn(rng, G)
    d1 = (g = ["g$(i)" for i in 1:G], x1 = x1, x2 = x2,
          y1 = 0.3 .+ 0.5 .* x1 .+ randn(rng, G), y2 = -0.3 .+ 0.4 .* x2 .+ randn(rng, G))
    for method in (:ML, :REML)
        err = try drm(_BRE_F0, Gaussian(); data = d1, method = method); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("one row", err.msg) && occursin("only their sum is identified", err.msg)
    end
    # not refused: singleton groups beside replicated ones (the unbalanced fixture has four)
    d = _bre_data("interior_unbal.csv")
    cnt = Dict{String,Int}(); for g in d.g; cnt[g] = get(cnt, g, 0) + 1; end
    @test count(==(1), values(cnt)) == 4
    @test _rf_quiet(() -> drm(_BRE_F0, Gaussian(); data = d)) isa DRModels.DrmFit
    # not refused: one row per group, but two of sigma1, sigma2, rho12 change with a covariate
    @test _rf_quiet(() -> drm(_BRE_FC, Gaussian(); data = d1)) isa DRModels.DrmFit
    # refused: only ONE of the three changes with a covariate. A line of equally good splits of the
    # sum is left (the fit used to run and return a point on that ridge).
    for (k1, k2, kr) in ((true, false, false), (false, true, false), (false, false, true)), method in (:ML, :REML)
        f1 = bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)),
                sigma1 = k1 ? @formula(sigma1 ~ x1) : @formula(sigma1 ~ 1),
                sigma2 = k2 ? @formula(sigma2 ~ x1) : @formula(sigma2 ~ 1),
                rho12 = kr ? @formula(rho12 ~ x1) : @formula(rho12 ~ 1))
        err = try drm(f1, Gaussian(); data = d1, method = method); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("one row", err.msg) && occursin("fewer than two", err.msg) &&
              occursin("is not enough", err.msg)
    end
    # refused: two of the three change, but only over two distinct rows. Two rows give two sums of the
    # group and residual covariance, 6 numbers, for 8 variance parameters.
    f2 = bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)),
            sigma1 = @formula(sigma1 ~ h), sigma2 = @formula(sigma2 ~ h), rho12 = @formula(rho12 ~ 1))
    dh = merge(d1, (h = [isodd(i) ? "a" : "b" for i in 1:G],))
    for method in (:ML, :REML)
        err = try drm(f2, Gaussian(); data = dh, method = method); nothing catch e; e end
        @test err isa ArgumentError && occursin("too few distinct values", err.msg)
    end
    # one group with two rows is enough
    d2 = (g = vcat(d1.g, "g1"), x1 = vcat(d1.x1, 0.2), x2 = vcat(d1.x2, -0.1), y1 = vcat(d1.y1, 0.4), y2 = vcat(d1.y2, 0.0))
    @test _rf_quiet(() -> drm(_BRE_F0, Gaussian(); data = d2)) isa DRModels.DrmFit
end

@testset "bivariate (1|p|g): simulate and bootstrap check the rows (finding 4)" begin
    d = _bre_data("interior_unbal.csv")
    fit = _rf_quiet(() -> drm(_BRE_F0, Gaussian(); data = d))
    # two rows of the same group, swapped: the grouping column is unchanged
    i, j = findall(==(d.g[1]), d.g)[1:2]
    perm = collect(eachindex(d.g)); perm[i], perm[j] = perm[j], perm[i]
    ds = map(c -> c[perm], d)
    @test ds.g == d.g && ds.x1 != d.x1
    for call in (() -> DRModels.simulate(fit; data = ds, rng = MersenneTwister(1)),
                 () -> DRModels.bootstrap_ci(fit; data = ds, B = 4, rng = MersenneTwister(1)))
        err = try _rf_quiet(call); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("not the fitted rows in the fitted order", err.msg)
    end
    # the fitted table itself is accepted, and so is a table with other response values (a replicate)
    y = DRModels.simulate(fit; data = d, rng = MersenneTwister(2))
    @test length(y[:mu1]) == length(d.y1)
    drep = merge(d, (y1 = y[:mu1], y2 = y[:mu2]))
    @test DRModels.simulate(fit; data = drep, rng = MersenneTwister(2)) == y
end

@testset "bivariate (1|p|g): post-fit functions include the group effects or refuse" begin
    d = _bre_data("interior_unbal.csv")
    n = length(d.y1)
    for method in (:ML, :REML)
        fit = _rf_quiet(() -> drm(_BRE_F0, Gaussian(); data = d, method = method))
        Σ = fit.ranef.Sigma_g
        U = DRModels.ranef(fit)[:g]
        gi = fit.ranef.group_index
        @test size(U) == (2, maximum(gi))
        # vc: the 2x2 group covariance under the grouping factor (was an empty Dict)
        v = DRModels.vc(fit)
        @test collect(keys(v)) == [:g]
        @test v[:g] == Σ
        @test v[:g] ≈ DRModels.lc_to_cov(fit.theta[(end-2):end], 2)
        # re_sd: the two group SDs, named by group and response (was an empty Dict)
        sds = DRModels.re_sd(fit)
        @test sds isa Dict{Symbol,Float64}
        @test sort(collect(keys(sds))) == [:g_mu1, :g_mu2]
        @test sds[:g_mu1] == sqrt(Σ[1, 1]) && sds[:g_mu2] == sqrt(Σ[2, 2])
        @test [sds[:g_mu1], sds[:g_mu2]] ≈ sqrt.(diag(v[:g]))
        @test sds[:g_mu1] > 0.1 && sds[:g_mu2] > 0.1
        @test DRModels.re_sd(fit; scale = :drmtmb) == sds          # no tree scale on this route
        # fitted, residuals and predict(fit): X b + u_g
        fc = fitted(fit); fz = fitted(fit; re = :zero)
        @test fc[:mu1] ≈ fz[:mu1] .+ U[1, gi] && fc[:mu2] ≈ fz[:mu2] .+ U[2, gi]
        @test maximum(abs, fc[:mu1] .- fz[:mu1]) > 0.1
        @test residuals(fit)[:mu1] ≈ d.y1 .- fc[:mu1]
        @test residuals(fit; re = :zero)[:mu2] ≈ d.y2 .- fz[:mu2]
        p = predict(fit)                                            # was refused ("does not keep them per row")
        @test p[:mu1] == fc[:mu1] && p[:mu2] == fc[:mu2]
        @test predict(fit; type = :link)[:mu1] == fc[:mu1]
        @test_throws ArgumentError predict(fit; se = true)
        # predict with data: population level, as on every route
        pd = predict(fit, d)
        @test pd[:mu1] ≈ fz[:mu1] && pd[:mu2] ≈ fz[:mu2]
        # refusals by name
        @test_throws ArgumentError residuals(fit; type = :pearson)
        @test_throws ArgumentError residuals(fit; type = :quantile)
        err = try DRModels.simulate(fit); nothing catch e; e end
        @test err isa ArgumentError && occursin("data", err.msg)
        @test_throws ArgumentError DRModels.bootstrap_ci(fit; B = 4, rng = MersenneTwister(1))
        # simulate(fit; data): fresh group effects. Over many draws the variance of the group means of
        # (draw - X b) is Sigma_g[k, k] + sigma_k^2 / n_g; without the group effect it would be the
        # second term only.
        sims = DRModels.simulate(fit; data = d, nsim = 400, rng = MersenneTwister(11))
        big = [k for k in 1:maximum(gi) if count(==(k), gi) >= 6]
        for (key, kk, sg) in ((:mu1, 1, fit.scales[:sigma1][1]), (:mu2, 2, fit.scales[:sigma2][1]))
            vr = mean(big) do k
                rows = findall(==(k), gi)
                var([mean(s[key][rows] .- fz[key][rows]) for s in sims]) - sg^2 / length(rows)
            end
            @test isapprox(vr, Σ[kk, kk]; rtol = 0.2)
        end
        # and the two effects of a group are drawn together: covariance of the two group means
        cv = mean(big) do k
            rows = findall(==(k), gi)
            cov([mean(s[:mu1][rows] .- fz[:mu1][rows]) for s in sims], [mean(s[:mu2][rows] .- fz[:mu2][rows]) for s in sims]) -
                fit.scales[:rho12][1] * fit.scales[:sigma1][1] * fit.scales[:sigma2][1] / length(rows)
        end
        @test isapprox(cv, Σ[1, 2]; atol = 0.2 * sqrt(Σ[1, 1] * Σ[2, 2]))
        # re = :zero draws have no group effect
        z = DRModels.simulate(fit; re = :zero, nsim = 400, rng = MersenneTwister(12))
        vz = mean(big) do k
            rows = findall(==(k), gi)
            var([mean(s[:mu1][rows] .- fz[:mu1][rows]) for s in z]) - fit.scales[:sigma1][1]^2 / length(rows)
        end
        @test abs(vz) < 0.2 * Σ[1, 1]
        # bootstrap: every coefficient, the group covariance block included
        bs = _rf_quiet(() -> DRModels.bootstrap_result(fit; data = d, B = 6, rng = MersenneTwister(3)))
        @test bs.used == 6 && bs.failed == 0
        @test count(r -> r.param === :groupcov, bs.summary) == 3
        @test all(r -> isfinite(r.std_error) && r.std_error > 0, bs.summary)
        @test bs.refit_estimation_method === method
    end
end

@testset "bivariate (1|p|g): the R bridge exports the pair" begin
    d = _bre_data("interior_unbal.csv")
    dd = Dict(String(k) => v for (k, v) in pairs(d))
    form = Dict("mu1" => "y1 ~ x1 + (1 | p | g)", "mu2" => "y2 ~ x2 + (1 | p | g)",
                "sigma1" => "sigma1 ~ 1", "sigma2" => "sigma2 ~ 1", "rho12" => "rho12 ~ 1")
    for method in ("ML", "REML")
        fit = _rf_quiet(() -> drm(_BRE_F0, Gaussian(); data = d, method = Symbol(method)))
        b = _rf_quiet(() -> DRModels.drm_bridge(; formula = form, family = "biv_gaussian", data = dd,
                                                options = Dict{String,Any}("method" => method)))
        @test b["estim_method"] == method
        @test b["loglik"] ≈ fit.loglik
        @test b["convergence_status"] == "converged"
        @test all(isfinite, b["vcov"])
        gc = b["group_covariance"]
        @test gc["kind"] == "biv_ordinary_re_v1"
        @test gc["group"] == "g" && gc["label"] == "p" && gc["axes"] == ["mu1", "mu2"]
        @test gc["sigma_g"] ≈ fit.ranef.Sigma_g
        @test gc["sd"]["mu1"] ≈ sqrt(fit.ranef.Sigma_g[1, 1]) && gc["sd"]["mu2"] ≈ sqrt(fit.ranef.Sigma_g[2, 2])
        @test gc["correlation"] ≈ fit.ranef.Sigma_g[1, 2] / sqrt(fit.ranef.Sigma_g[1, 1] * fit.ranef.Sigma_g[2, 2])
        @test gc["effects"] ≈ DRModels.ranef(fit)[:g]
        @test gc["n_groups"] == size(gc["effects"], 2) == maximum(gc["group_index"])
        # bridge `fitted` is population level; adding `eta_re` gives the conditional values of `fitted(fit)`
        @test b["fitted"]["mu1"] .+ gc["eta_re"]["mu1"] ≈ fitted(fit)[:mu1]
        @test b["fitted"]["mu2"] .+ gc["eta_re"]["mu2"] ≈ fitted(fit)[:mu2]
        # the default uncertainty target is one SD row, which this model does not have: refused by name
        err = try
            DRModels.drm_bridge_inference(; formula = form, family = "biv_gaussian", data = dd,
                                          options = Dict{String,Any}("method" => method)); nothing
        catch e; e end
        @test err isa ArgumentError
        @test occursin("no single SD target", err.msg) && occursin("group_covariance", err.msg)
    end
    # a residual-only bivariate fit has no such entry
    form0 = Dict("mu1" => "y1 ~ x1", "mu2" => "y2 ~ x2", "sigma1" => "sigma1 ~ 1", "sigma2" => "sigma2 ~ 1", "rho12" => "rho12 ~ 1")
    b0 = _rf_quiet(() -> DRModels.drm_bridge(; formula = form0, family = "biv_gaussian", data = dd))
    @test !haskey(b0, "group_covariance")
end
