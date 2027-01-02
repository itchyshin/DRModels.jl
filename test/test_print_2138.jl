using DRModels, Test

# Native drmTMB 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b, pkgload::load_all()
# on Totoro. Same data/formulas below, factor(g), REML=TRUE for :REML,
# drm_control(se=FALSE) for se=false. Compare the rendered numbers to the
# unrounded fit$logLik and coef(fit) behind print(fit), allowing 4 decimals.
@testset "Plain-text fit display against drmTMB (Refs #2138)" begin
    i = 1:80
    g = repeat(1:10, inner=8)
    x = repeat(range(-1, 1, length=8), 10)
    w0 = 0.3 .+ 0.7x .+ 0.4cos.(1.3i)
    y = 1.2 .+ 0.5x .+ 0.8sin.(2g) .+ 0.5sin.(2.2i) .+ 0.4w0
    b = Float64.(mod.(17i, 37) .< 19 .+ 8x)
    k = mod.(11i, 5) .+ (x .> 0)
    data = (; y, g, x, b, k)
    plain(fit) = sprint(show, MIME"text/plain"(), fit)
    function check(fit, ll, intercept, slope; estimator="ML", status="converged", n=80)
        s = plain(fit)
        @test occursin("nobs = $n", s)
        @test occursin("estimator = $estimator", s)
        @test occursin("convergence_status = $status", s)
        @test occursin("optimizer_code = 0", s)
        @test parse(Float64, match(r"logLik = (\S+)", s)[1]) ≈ ll atol=6e-5
        @test parse(Float64, match(r"(?m)^\s*\(Intercept\)\s+(\S+)", s)[1]) ≈ intercept atol=6e-5
        @test parse(Float64, match(r"(?m)^\s*x\s+(\S+)", s)[1]) ≈ slope atol=6e-5
        return s
    end

    @testset "fixed and grouped Gaussian" begin
        f = bf(@formula(y ~ x))
        a, z = 1.36957560064, 0.77625613112
        s = check(drm(f, Gaussian(); data), -82.99003191046, a, z)
        @test !occursin("random-effect terms", s)
        off = drm(f, Gaussian(); data, control=DRMControl(se=false))
        s = check(off, -82.99003191046, a, z)
        @test occursin("standard errors: unavailable", s)
        @test !occursin("Std.Error", s)
        for (method, ll) in ((:ML, -53.72432525613), (:REML, -56.25594611632))
            fit = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data, method)
            s = check(fit, ll, a, z; estimator=string(method))
            @test occursin("mu random-effect terms: 1", s)
            @test !occursin("sigma random-effect terms", s)
        end
        slope = drm(bf(@formula(y ~ x + (1 + x | g))), Gaussian(); data)
        s = check(slope, -53.59927570841, a, z; status="boundary")
        @test occursin("mu random-effect terms: 2", s)
        scale = drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | g))), Gaussian(); data)
        s = check(scale, -82.99003191134, a, z; status="boundary")
        @test occursin("sigma random-effect terms: 1", s)
        @test !occursin("mu random-effect terms", s)
        priors = drm_priors(drm_prior_normal(dpar="mu", coef="x", sd=0.5))
        s = check(drm(f, Gaussian(); data, priors), -83.04911430645, a, 0.73615680518; estimator="MAP")
        @test occursin("data likelihood", s)
        @test occursin("local penalized curvature", s)
    end

    @testset "link and skipped uncertainty" begin
        f = bf(@formula(b ~ x))
        s = check(drm(f, Binomial(); data), -51.49926877432, 0.11044165556, 0.99234113529)
        @test occursin("logit link", s)
        @test !occursin("skipped", s)
        s = check(drm(f, Binomial(:probit); data, se=false), -51.49110480487, 0.06932548508, 0.61546845037)
        @test occursin("probit link", s)
        @test occursin("standard errors: unavailable", s) && occursin("skipped", s)
        @test !occursin("Std.Error", s)
        check(drm(bf(@formula(k ~ x)), Poisson(); data), -142.59188882064, 0.90090727504, 0.26836065358)
        k2 = round.(k .* exp.(sin.(2g)))
        countfit = drm(bf(@formula(k2 ~ x + (1 | g))), Poisson(); data=(; k2, x, g), marginal=:Laplace)
        s = check(countfit, -178.27834574451, 0.94304095262, 0.25234623662)
        @test occursin("mu random-effect terms: 1", s)
    end

    @testset "joint Gaussian fixed effects" begin
        mask(v) = [j % 7 == 0 ? missing : v[j] for j in i]
        levels = ["A", "B", "C"]
        w, h = mask(w0), mask(b)
        # R indices: 1 + ((i * 11) %% 17) %% 3. Use ordered(a) for cumulative_logit().
        a = mask(levels[1 .+ mod.(mod.(11i, 17), 3)])
        @test [count(==(l), skipmissing(a)) for l in levels] == [24, 24, 21]
        t = [j % 9 == 0 ? missing : sin(1.7j) + x[j] for j in i]
        joint(f, imp) = drm(f, Gaussian(); data=(; y, x, x2=x, w, h, a, t),
                            missing=miss_control(predictor="model"), impute=imp)
        continuous = joint(bf(@formula(y ~ x + mi(w))), (w=@formula(w ~ x),))
        s = check(continuous, -93.18354794626, 1.33907193434, 0.70305827919)
        @test occursin("mi(w)", s) && occursin("mi_w:", s)
        @test occursin(r"sigma_mi_w:\s+w\s+0\.2807", s)
        @test !occursin("mi_x", s)
        partial = [j in (5, 9) ? missing : y[j] for j in i]
        included = drm(bf(@formula(y ~ x + mi(w))), Gaussian(); data=(; y=partial, x, w),
                       missing=miss_control(response="include", predictor="model"), impute=(w=@formula(w ~ x),))
        check(included, -91.97229430570, 1.34147657178, 0.70609407009; n=78)
        two = joint(bf(@formula(y ~ x + mi(w) + mi(t))), (w=@formula(w ~ x), t=@formula(t ~ x)))
        s = check(two, -170.72082560336, 1.33909306848, 0.70198226424)
        @test occursin(r"sigma_mi_t:\s+t\s+0\.7103", s)
        @test occursin("mi_w:", s) && occursin("mi_t:", s)
        binary = joint(bf(@formula(y ~ x + mi(h))), (h=impute_model(@formula(h ~ x); family=Binomial()),))
        s = check(binary, -125.39206408069, 1.48695034052, 0.83644130601)
        @test occursin(r"mi_h:\s+\(Intercept\)\s+0\.1219", s)
        @test !occursin("sigma_mi_h", s)
        for (fam, ll, intercept, slope, marker, term, coef_r) in (
                (CategoricalLogit(), -153.77193493373, 1.34139786735, 0.78106673398, "mi(a)B", "B:x", 1.16080419251),
                (CumulativeLogit(), -158.57974019650, 1.37110983927, 0.77964230001, "mi(a).L", "x", -0.08549300506))
            imp = (a=impute_model(@formula(a ~ x); family=fam, levels),)
            s = check(joint(bf(@formula(y ~ x + mi(a))), imp), ll, intercept, slope)
            @test occursin(marker, s) && occursin("mi_a:", s)
            block = last(split(s, "mi_a:"))
            row = only(filter(line -> startswith(strip(line), term * " "), split(block, '\n')))
            @test parse(Float64, last(split(row))) ≈ coef_r atol=6e-5
            @test !occursin("rawcut", s)
        end
        aliased = joint(bf(@formula(y ~ x + x2 + mi(w))), (w=@formula(w ~ x),))
        s = plain(aliased)
        @test occursin("convergence_status = degenerate", s)
        @test occursin("optimizer_code = 0", s)
        @test occursin("covariance: unavailable", s)
        @test parse(Float64, match(r"logLik = (\S+)", s)[1]) ≈ -93.18354794790 atol=6e-5
    end
end
