# refs #1488, #1381: `predict_parameters(fit)` without new data returns every distributional
# parameter for the rows of the fit. Without random effects it equals
# `predict_parameters(fit, data)`; with them `:mu` is conditional on the fitted modes, like
# `predict(fit)`. A parameter the fit does not keep for each row is refused by name.
# Also: `predict(fit)` for the structured Tweedie fits, which used to keep no modes.
module Test1488PredictParametersNoData

using DRModels, Test, Random, LinearAlgebra
import Distributions

_msg(f) = try; f(); "" catch e; e isa ArgumentError ? e.msg : rethrow(); end

function _same_as_data(fit, data; rtol = 1e-7, rows = Colon())
    for type in (:response, :link)
        a, b = predict_parameters(fit; type), predict_parameters(fit, data; type)
        @test Set(keys(a)) == Set(keys(b))
        for k in keys(b)
            @test a[k] ≈ b[k][rows] rtol = rtol atol = 1e-9
        end
    end
end

@testset "predict_parameters(fit) without new data" begin
    @testset "fixed effects: equals predict_parameters(fit, data)" begin
        rng = MersenneTwister(1488)
        n = 200
        x = randn(rng, n)
        lam = exp.(0.8 .+ 0.3 .* x)
        p = 1 ./ (1 .+ exp.(-(0.2 .+ 0.6 .* x)))
        s1, sx = @formula(sigma ~ 1), @formula(sigma ~ x)
        pois = Float64[rand(rng, Distributions.Poisson(l)) for l in lam]
        nb = Float64[rand(rng, Distributions.NegativeBinomial(2.0, 2 / (2 + l))) for l in lam]
        beta = [rand(rng, Distributions.Beta(8q, 8(1 - q))) for q in p]
        zob = [r < 0.15 ? 0.0 : r > 0.85 ? 1.0 : beta[i] for (i, r) in enumerate(rand(rng, n))]
        zip = [rand(rng) < 0.3 ? 0.0 : v for v in pois]
        tw = [rand(rng) < 0.25 ? 0.0 : v for v in exp.(0.3 .+ 0.3 .* x .+ 0.5 .* randn(rng, n))]
        s = Float64[rand(rng, Distributions.Binomial(10, q)) for q in beta]
        cases = [
            ("Gaussian", Gaussian(), bf(@formula(y ~ x), sx), 1 .+ 0.5 .* x .+ exp.(-0.3 .+ 0.3 .* x) .* randn(rng, n)),
            ("Student", Student(), bf(@formula(y ~ x), sx), 0.3 .+ 0.5 .* x .+ rand(rng, Distributions.TDist(4), n)),
            ("SkewNormal", SkewNormal(), bf(@formula(y ~ x), s1), 0.3 .+ 0.5 .* x .+ rand(rng, Distributions.SkewNormal(0, 1, 3), n)),
            ("LogNormal", LogNormal(), bf(@formula(y ~ x), sx), exp.(0.3 .+ 0.4 .* x .+ 0.3 .* randn(rng, n))),
            ("Gamma", Gamma(), bf(@formula(y ~ x), sx), [rand(rng, Distributions.Gamma(4.0, l / 4)) for l in lam]),
            ("Beta", Beta(), bf(@formula(y ~ x), sx), beta),
            ("Poisson", Poisson(), bf(@formula(y ~ x)), pois),
            ("ZIP", Poisson(), bf(@formula(y ~ x), @formula(zi ~ 1)), zip),
            ("NegBinomial2", NegBinomial2(), bf(@formula(y ~ x), sx), nb),
            ("Binomial", Binomial(), bf(@formula(y ~ x)), Float64[rand(rng) < q for q in p]),
            ("Tweedie", Tweedie(), bf(@formula(y ~ x), sx), tw),
            ("ZeroOneBeta", ZeroOneBeta(), bf(@formula(y ~ x), s1), zob),
            ("CumulativeLogit", CumulativeLogit(), bf(@formula(y ~ x)),
             Float64[1 + (e > -0.6) + (e > 0.6) for e in 0.5 .* x .+ rand(rng, Distributions.Logistic(), n)]),
        ]
        @testset "$name" for (name, fam, form, y) in cases
            data = (; y, x)
            _same_as_data(drm(form, fam; data), data)
        end
        @testset "BetaBinomial" begin
            data = (; s, f = 10 .- s, x)
            _same_as_data(drm(bf(@formula(cbind(s, f) ~ x), s1), BetaBinomial(); data), data)
        end
        @testset "bivariate $(nameof(typeof(fam)))" for (fam, g) in ((Gaussian(), identity), (LogNormal(), v -> exp.(v)))
            data = (; y1 = g(1 .+ 0.5 .* x .+ randn(rng, n)), y2 = g(0.2 .- 0.3 .* x .+ randn(rng, n)), x)
            fit = drm(bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x), rho12 = @formula(rho12 ~ x)), fam; data)
            _same_as_data(fit, data)
        end
    end

    @testset "a single coefficient that is not an intercept is not a constant" begin
        rng = MersenneTwister(1387)
        x = rand(rng, 80) .+ 0.5
        data = (; y = 0.4 .+ 0.3 .* x .+ exp.(-0.6 .* x) .* randn(rng, 80), x)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 0 + x)), Gaussian(); data)
        @test predict_parameters(fit; type = :link)[:sigma] ≈ x .* only(coef(fit, :sigma))
        _same_as_data(fit, data)
    end

    @testset "LogNormal :mu agrees with predict on both scales (#1354)" begin
        rng = MersenneTwister(3)
        x = randn(rng, 60)
        data = (; y = exp.(0.3 .+ 0.4 .* x .+ 0.3 .* randn(rng, 60)), x)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), LogNormal(); data)
        @test predict_parameters(fit)[:mu] == predict(fit)
        @test predict_parameters(fit; type = :link)[:mu] == predict(fit)
    end

    @testset "rows with a missing response are not returned" begin
        x = collect(range(-1, 1; length = 40))
        y = Union{Missing,Float64}[1 + 0.5v + 0.2sin(9v) * exp(v) for v in x]
        y[[4, 17]] .= missing
        data = (; y, x)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), Gaussian(); data)
        @test length(predict_parameters(fit)[:sigma]) == nobs(fit) == 38
        _same_as_data(fit, data; rows = .!ismissing.(y))
    end

    rng = MersenneTwister(1489)
    G, m = 15, 10
    g = repeat(1:G, inner = m)
    x = randn(rng, G * m)
    z = repeat(randn(rng, G), inner = m)
    eta = 0.4 .+ 0.3 .* x .+ (0.7 .* randn(rng, G))[g]
    s1 = @formula(sigma ~ 1)

    @testset "random effects: mu at the fitted modes, as predict(fit)" begin
        d = (; y = eta .+ 0.5 .* randn(rng, G * m), x, z, g)
        fit = drm(bf(@formula(y ~ x + (1 | g)), s1), Gaussian(); data = d)
        pp, pd = predict_parameters(fit), predict_parameters(fit, d)
        @test pp[:mu] == predict(fit)
        @test maximum(abs, pp[:mu] .- pd[:mu]) > 0.1
        @test pp[:sigma] ≈ pd[:sigma]
        @test Set(keys(pp)) == Set(keys(pd))
        # an SD regression keeps its per-row SD
        fit = drm(bf(@formula(y ~ x + (1 | g)), s1, @formula(sd(g) ~ z)), Gaussian(); data = d)
        @test predict_parameters(fit)[:sd] ≈ predict_parameters(fit, d)[:sd]
        @test predict_parameters(fit; type = :link)[:sd] ≈ predict_parameters(fit, d; type = :link)[:sd]
        # a route without modes refuses; it never returns population values
        K = [0.5^abs(i - j) for i in 1:G, j in 1:G]
        dp = (; y = Float64[rand(rng, Distributions.Poisson(exp(e))) for e in eta], x, g)
        fit = drm(bf(@formula(y ~ x + relmat(1 | g))), Poisson(); data = dp, K = K)
        @test_throws ArgumentError predict_parameters(fit)
    end

    @testset "sigma with a random effect" begin
        tau = (0.5 .* randn(rng, G))[g]
        d = (; y = 0.3 .+ 0.2 .* x .+ exp.(-0.5 .+ tau) .* randn(rng, G * m), x, g)
        # this route keeps the population sigma only: refused by name
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | g))), Gaussian(); data = d)
        msg = _msg(() -> predict_parameters(fit))
        @test occursin("`sigma`", msg) && occursin("predict_parameters(fit, data)", msg)
        # the sd(g, sigma) route keeps the conditional sigma
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | g)), @formula(sd(g, sigma) ~ 1)),
                  Gaussian(); data = d)
        b = fit.scales[:sigma_random_effect][g]
        @test maximum(abs, b) > 0.1
        @test log.(predict_parameters(fit)[:sigma]) ≈ coef(fit, :sigma)[1] .+ b
        # With two SD formulas the blocks have internal names; the refusal names the formula
        # the user wrote.
        fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1 + (1 | g)), @formula(sd(g) ~ z),
                     @formula(sd(g, sigma) ~ z)), Gaussian(); data = merge(d, (; z)))
        msg = _msg(() -> predict_parameters(fit))
        @test occursin("does not keep `sd(g)` for each fitted row", msg)
        @test !occursin("sdtarget_", msg)
        @test DRModels._sd_block_label.([:mu, :sd, first(fit.blocks[4])]) == ["mu", "sd", "sd(g, sigma)"]
        # The block of a phylogenetic SD formula is `:sd_phylo` and does not carry the group:
        # the refusal reads the formula of the fit.
        fit = drm(bf(@formula(y ~ x + phylo(1 | g)), @formula(sigma ~ 1),
                     @formula(sd(g, phylogenetic) ~ z)), Gaussian(); data = merge(d, (; z)),
                  tree = random_balanced_tree(length(unique(d.g)); branch_length = 0.2))
        msg = _msg(() -> predict_parameters(fit))
        @test occursin("does not keep `sd(g, phylogenetic)` for each fitted row", msg)
        @test !occursin("sd_phylo", msg)
        @test DRModels._sd_block_label(fit, :mu) == "mu"
        dl = merge(d, (; y = exp.(d.y)))
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | g))), LogNormal(); data = dl)
        @test predict_parameters(fit)[:sigma] ≈ fit.scales[:cond_fit_sigma]
        @test !(predict_parameters(fit)[:sigma] ≈ fit.scales[:sigma])
    end

    @testset "meta_V: sigma is the heterogeneity SD, not sqrt(v + sigma^2)" begin
        v = 0.02 .+ 0.1 .* rand(rng, G * m)
        d = (; y = eta .+ sqrt.(v) .* randn(rng, G * m), x, v)
        fit = drm(bf(@formula(y ~ x + meta_V(v)), s1), Gaussian(); data = d)
        _same_as_data(fit, d)
        @test !(predict_parameters(fit)[:sigma] ≈ fit.scales[:sigma])
        fit = drm(bf(@formula(y ~ x + meta_V(v)), @formula(sigma ~ x)), Gaussian(); data = d)
        @test occursin("`sigma`", _msg(() -> predict_parameters(fit)))
    end

    @testset "refusals" begin
        d = (; y = eta .+ randn(rng, G * m), x)
        fit = drm(bf(@formula(y ~ x), s1), Gaussian(); data = d)
        @test occursin("se = true", _msg(() -> predict_parameters(fit; se = true)))
        @test occursin("type", _msg(() -> predict_parameters(fit; type = :mean)))
        bare = deepcopy(fit)
        delete!(bare.scales, :sigma)
        @test occursin("`sigma`", _msg(() -> predict_parameters(bare)))
        # a value on a clamp of the likelihood does not give its linear predictor back
        y = [rand(rng, Distributions.Gamma(4.0, exp(e) / 4)) for e in eta]
        fit = drm(bf(@formula(y ~ x), s1), Gamma(); data = (; y, x))
        fit.scales[:sigma] .= exp(-15.0)
        @test predict_parameters(fit)[:sigma] == fit.scales[:sigma]
        @test occursin("type = :link", _msg(() -> predict_parameters(fit; type = :link)))
    end
end

@testset "structured Tweedie fits: predict(fit) at the fitted modes" begin
    rng = MersenneTwister(13881)
    G, m = 16, 8
    gi = repeat(1:G; inner = m)
    K = 0.45 .^ abs.(reshape(1:G, :, 1) .- reshape(1:G, 1, :))
    zg = repeat([0.0, 1.0], G ÷ 2)
    x = rand(rng, G * m) .* 2 .- 1
    latent = cholesky(Symmetric(K)).L * randn(rng, G)
    eta = 0.35 .+ 0.2 .* x .+ exp.(-0.3 .+ 0.4 .* zg)[gi] .* latent[gi]
    y = map(eta) do e
        mu, phi, pw = exp(e), 0.65^2, 1.5
        c = rand(rng, Distributions.Poisson(mu^(2 - pw) / (phi * (2 - pw))))
        c == 0 ? 0.0 : rand(rng, Distributions.Gamma(c * (2 - pw) / (pw - 1), phi * (pw - 1) * mu^(pw - 1)))
    end
    data = (; y, x, z = zg[gi], group = ["g$k" for k in gi])
    form = bf(@formula(y ~ x + relmat(1 | group)), @formula(sigma ~ 1), @formula(nu ~ 1), @formula(sd(group, relmat) ~ z))
    fit = drm(form, Tweedie(); data, K = K, g_tol = 1e-5)
    b = only(values(ranef(fit)))
    @test maximum(abs, b) > 0.05
    link = predict(fit, data; type = :link) .+ b[gi]
    @test predict(fit; type = :link) ≈ link rtol = 1e-8
    @test predict(fit) ≈ exp.(link) rtol = 1e-8
    @test predict(fit) == fitted(fit) == predict(fit; type = :mean)
    @test fitted(fit; re = :zero) ≈ predict(fit, data)
    @test residuals(fit) ≈ y .- predict(fit)
    pp, pd = predict_parameters(fit), predict_parameters(fit, data)
    @test Set(keys(pp)) == Set(keys(pd)) == Set((:mu, :sigma, :nu, :sd))
    @test pp[:mu] == predict(fit)
    @test all(pp[k] ≈ pd[k] for k in (:sigma, :nu, :sd))
    @test predict_parameters(fit; type = :link)[:sd] ≈ log.(pd[:sd])

    # rows with a missing response: the modes stay on the rows they belong to
    ym = Vector{Union{Missing,Float64}}(y)
    ym[[2, 37]] .= missing
    used = .!ismissing.(ym)
    dm = merge(data, (; y = ym))
    fm = drm(form, Tweedie(); data = dm, K = K, g_tol = 1e-5)
    bm = only(values(ranef(fm)))
    @test length(predict(fm)) == nobs(fm) == count(used)
    @test predict(fm; type = :link) ≈ (predict(fm, dm; type = :link) .+ bm[gi])[used] rtol = 1e-8
    @test predict_parameters(fm)[:sd] ≈ predict_parameters(fm, dm)[:sd][used]
end

end
