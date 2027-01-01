using DRModels, Test

@testset "drmTMB summary report (Refs #2138)" begin
    x = repeat([-1., 0., 1.], 8)
    g = repeat(1:8, inner = 3)
    y = 2 .+ 0.6 .* x .+ repeat([-1, 0, 1, 2, -2, -1, 0, 1], inner = 3) .+
        [0.3, -0.4, 0.1, -0.3, 0.1, 0.9, 0.4, -0.5, 0.3, -0.6, 0.7, -0.2,
         0.3, 0.2, -0.1, 0.8, -0.4, 0.5, -0.1, 0.6, -0.6, 0.1, -0.2, 0.8]
    data = (; x, y, g, z = sin.(1:24) .+ 0.35 .* y)
    form = bf(@formula(y ~ 1 + x), @formula(sigma ~ 1))
    fit = drm(form, Gaussian(); data)
    @test sprint(show, summary(fit)) == sprint(show, coeftable(fit))
    s = summary(fit; report = :drmtmb)
    @test s.nobs == 24
    @test s.estimator === :ML
    @test s.convergence_status === :converged
    @test_throws ArgumentError summary(fit; report = :unknown)

    # Native drmTMB main 58d51ecda9, pkgload::load_all on Totoro, one core.
    # Same data and formulas in R (factor(g), gaussian(), biv_gaussian()).
    # Allow for separate optimizers and TMB's numerical Hessian for the SEs.
    @test s.logLik ≈ -39.8270376039365 atol=1e-7
    @test s.converged && s.pd_hessian && isempty(s.boundary_params)
    @test s.convergence == 0 && s.max_gradient < 0.001
    @test getproperty.(s.coefficients, :parm) == ["mu:(Intercept)", "mu:x", "sigma:(Intercept)"]
    @test getproperty.(s.coefficients, :estimate) ≈ [2.1125, 0.65, 0.240521366959761] atol=1e-7
    @test getproperty.(s.coefficients, :std_error) ≈
          [0.259627972352444, 0.317978027608426, 0.144337519184960] atol=1e-6
    scale = only(s.parameters)
    @test scale.parm == "sigma" && scale.scale === :response
    @test scale.estimate ≈ 1.27191211043374 atol=1e-7
    @test scale.std_error ≈ 0.183584638641313 atol=1e-6
    @test isempty(s.covariance) && isempty(s.derived)
    @test !s.conf_int && isnothing(s.confint)
    @test occursin("mu:x", sprint(show, MIME"text/plain"(), s))

    varying = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data)
    v = summary(varying; report = :drmtmb)
    p = only(v.parameters)
    @test p.parm == "fitted:sigma" && !p.profile_ready && isnan(p.std_error)
    @test [p.minimum, p.estimate, p.maximum] ≈
          [1.10412384185519, 1.26648095759519, 1.43610008794026] atol=1e-6
    @test v.logLik ≈ -39.5863242113538 atol=1e-7
    @test isempty(v.derived) && occursin("residual variance", sprint(show, v))

    grouped = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1))
    m = summary(drm(grouped, Gaussian(); data); report = :drmtmb)
    @test length(m.coefficients) == 3 && isempty(m.covariance)
    @test m.logLik ≈ -29.6655388930503 atol=1e-7
    @test m.sdpars[:mu]["(1 | g)"] ≈ 1.157156176437172 atol=1e-6
    @test getproperty.(m.parameters, :std_error) ≈ [0.0933323721583375, 0.3096888530814342] atol=2e-6
    d = only(m.derived)
    @test d.parm == "derived:total_variance_share(g)"
    @test [d.estimate, d.random_effect_variance, d.residual_variance] ≈
          [0.827693892662898, 1.3390104166667, 0.278749999999863] atol=1e-6
    @test occursin("Derived summaries", sprint(show, m))

    # REML = TRUE in R. TMB uses a different mean-block SE convention.
    restricted = summary(drm(grouped, Gaussian(); data, method = :REML); report = :drmtmb)
    @test restricted.estimator === :REML && restricted.estimator_exact
    @test restricted.logLik ≈ -30.6642851455313 atol=1e-7
    @test only(restricted.derived).estimate ≈ 0.837939902340549 atol=1e-6

    ys = y .+ x .* repeat([-0.9, 0.4, 0.8, 0.7, -0.6, 0.9, -0.2, -0.8], inner = 3)
    slope = drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1)), Gaussian();
                data = (; y = ys, x, g))
    r = summary(slope; report = :drmtmb)
    c = only(r.covariance)
    @test c.from_coef == "(Intercept)" && c.to_coef == "x"
    @test [c.from_sd, c.to_sd, c.correlation, c.covariance] ≈
          [1.13992415683384, 0.645053292372055, 0.705978826747306, 0.519114583333399] atol=1e-6
    @test getproperty.(r.parameters, :std_error) ≈
          [0.157618973977139, 0.315381591760636, 0.250432503552290, 0.302946072678631] atol=2e-6
    @test isempty(r.derived) && occursin("Random-effect covariance", sprint(show, r))

    biv = bf(mu1 = @formula(y ~ x), mu2 = @formula(z ~ x),
             sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1),
             rho12 = @formula(rho12 ~ 1))
    b = summary(drm(biv, Gaussian(); data); report = :drmtmb)
    @test b.logLik ≈ -63.8845736462097 atol=1e-7
    rho = only(filter(t -> t.dpar === :rho12, b.parameters))
    @test rho.estimate ≈ 0.226004595469543 atol=1e-7
    @test rho.std_error ≈ 0.1936977272223913 atol=1e-6
    @test isempty(b.covariance) && occursin("Fisher", sprint(show, b))

    count = repeat([0, 2, 4, 1, 3, 2, 2, 1], 3)
    poisson = drm(bf(@formula(count ~ x)), Poisson(); data = (; count, x))
    q = summary(poisson; report = :drmtmb)
    @test isempty(q.parameters) && isempty(q.derived)
    @test q.logLik ≈ -37.8603748497606 atol=1e-7

    # Check the structure against the existing Julia accessors. These two
    # fits are not used to assert cross-engine numerical agreement.
    ordinal = drm(bf(@formula(category ~ x)), CumulativeLogit();
                  data = (; x, category = repeat([1, 3, 2, 2, 1, 3, 3, 2], 3)))
    o = summary(ordinal; report = :drmtmb)
    @test issorted(o.ordinal.cutpoints) && length(o.ordinal.cutpoints) == 2
    @test all(t -> t.dpar === :mu, o.coefficients)
    @test occursin("Ordinal cutpoints", sprint(show, o))

    temporal_fit = drm(bf(@formula(y ~ x + temporal(1 | g, t, ar1)), @formula(sigma ~ 1)),
                       Gaussian(); data = (; x, g, y, t = repeat([1., 2., 3.], 8)))
    ts = summary(temporal_fit; report = :drmtmb)
    @test ts.temporal_parameters_point_only
    @test ts.corpars[:temporal]["phi"] == DRModels.temporal_parameters(temporal_fit).phi
    @test all(t -> isnan(t.std_error), ts.parameters)
    @test isempty(ts.derived) && occursin("point estimates only", sprint(show, ts))

    # Preserve failure disclosure even when the stored covariance is finite.
    failed = DRModels.DrmFit(fit.family, fit.blocks, fit.coefnames, fit.theta,
        fit.vcov, -1e18, fit.nobs, false, fit.means, fit.obs, fit.scales)
    bad = summary(failed; report = :drmtmb)
    @test isnan(bad.logLik) && !bad.converged
    @test occursin("FAILED FIT", sprint(show, bad))
    @test all(t -> isnan(t.std_error), bad.coefficients)

    skipped = summary(drm(form, Gaussian(); data, control = DRMControl(se = false)); report = :drmtmb)
    @test skipped.uncertainty.status === :skipped
    @test all(t -> isnan(t.std_error), [skipped.coefficients; skipped.parameters])
    @test occursin("skipped", sprint(show, skipped))
end
