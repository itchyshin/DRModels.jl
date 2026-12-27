# refs #1381: `predict(fit)` without new data returns the prediction for the rows of the fit, as
# drmTMB `predict(fit)`. Without random effects that is `predict(fit, data)`; with them it is
# conditional on the fitted modes, like `fitted(fit)`.
module TestIssue1381PredictNoData

using DRModels
using Test
using Random
import Distributions

function _check_predict_insample(fit, data; rtol = 1e-8)
    @test predict(fit) == predict(fit; type = :response)
    for type in (:response, :link, :mean)
        @test predict(fit; type) ≈ predict(fit, data; type) rtol = rtol
    end
    @test predict(fit; type = :mean) == fitted(fit)
end

_msg(f) = try; f(); "" catch e; e isa ArgumentError ? e.msg : rethrow(); end

@testset "#1381 predict(fit) without newdata" begin
    @testset "Gaussian location–scale" begin
        N = 40
        i = 1:N
        x = sin.(i)
        y = 1.0 .+ 0.5 .* x .+ 0.3 .* sin.(5.1 .* i)
        data = (; y, x)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data)
        _check_predict_insample(fit, data)
    end

    @testset "Poisson" begin
        Random.seed!(1381)
        n = 120
        x = randn(n)
        y = Float64[rand(Distributions.Poisson(exp(0.2 + 0.5x[i]))) for i in 1:n]
        data = (; y, x)
        fit = drm(bf(@formula(y ~ x)), Poisson(); data)
        _check_predict_insample(fit, data)
    end

    @testset "Binomial" begin
        Random.seed!(1382)
        n = 80
        x = randn(n)
        p = 1 ./ (1 .+ exp.(-(0.1 .+ 0.7 .* x)))
        y = Float64[rand() < p[i] ? 1.0 : 0.0 for i in 1:n]
        data = (; y, x)
        fit = drm(bf(@formula(y ~ x)), Binomial(); data)
        _check_predict_insample(fit, data)
    end

    @testset "Tweedie" begin
        Random.seed!(1383)
        n = 60
        x = randn(n)
        y = exp.(0.15 .+ 0.25 .* x .+ 0.2 .* randn(n))
        y = max.(y, 1e-4)
        data = (; y, x)
        fit = drm(bf(@formula(y ~ 1 + x), @formula(sigma ~ 1), @formula(nu ~ 1)),
                  Tweedie(); data)
        _check_predict_insample(fit, data; rtol = 1e-6)
    end

    @testset "LogNormal" begin
        Random.seed!(1384)
        n = 100
        x = randn(n)
        y = exp.(0.3 .+ 0.4 .* x .+ 0.25 .* randn(n))
        data = (; y, x)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), LogNormal(); data)
        _check_predict_insample(fit, data; rtol = 1e-7)
    end

    @testset "ZIP (zero-inflated Poisson)" begin
        Random.seed!(1385)
        n = 200
        x = randn(n)
        π = 0.25
        λ = exp.(0.15 .+ 0.35 .* x)
        y = Float64[
            rand() < π ? 0.0 : rand(Distributions.Poisson(λ[i])) for i in 1:n]
        data = (; y, x)
        fit = drm(bf(@formula(y ~ x), @formula(zi ~ 1)), Poisson(); data)
        _check_predict_insample(fit, data; rtol = 1e-7)
    end

    @testset "ZeroOneBeta" begin
        Random.seed!(1386)
        n = 300
        x = randn(n)
        μ = 1 ./ (1 .+ exp.(-(0.1 .+ 0.5 .* x)))
        y = clamp.(μ .+ 0.08 .* randn(n), 0.0, 1.0)
        data = (; y, x)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(zoi ~ 1),
                        @formula(coi ~ 1)),
                  ZeroOneBeta(); data)
        _check_predict_insample(fit, data; rtol = 1e-6)
    end

    @testset "JointFiniteDrmFit" begin
        ctl = miss_control(response = "include", predictor = "model")
        data = (; y = [0.5, 1.2, missing, 0.8, 2.1],
                x = ["low", "medium", missing, "high", "low"],
                z = [0.1, -0.2, 0.0, 0.4, -0.1])
        levels = ["low", "medium", "high"]
        form = bf(@formula(y ~ z + mi(x)), @formula(sigma ~ 1))
        specification = (x = impute_model(@formula(x ~ z);
                                         family = CumulativeLogit(), levels = levels),)
        jfit = drm(form, Gaussian(); data = data, impute = specification,
                   missing = ctl, g_tol = 1e-8)
        @test jfit isa JointFiniteDrmFit
        @test length(predict(jfit)) == nobs(jfit)
        @test predict(jfit) ≈ fitted(jfit)
        @test predict(jfit; type = :link) ≈ predict(jfit; type = :response)
        @test length(predict(jfit; dpar = :sigma)) == nobs(jfit)
        obs = findall(i -> !ismissing(data.x[i]) && !ismissing(data.y[i]), eachindex(data.y))
        newdata = (; z = data.z[obs], x = String.(data.x[obs]))
        @test predict(jfit, newdata) ≈ predict(jfit) rtol = 1e-12
        @test predict(jfit, newdata; type = :link) ≈ predict(jfit; type = :link) rtol = 1e-12
    end

    @testset "other families" begin
        rng = MersenneTwister(1387)
        n = 150
        x = randn(rng, n)
        lam = exp.(0.8 .+ 0.3 .* x)
        p = 1 ./ (1 .+ exp.(-(0.2 .+ 0.6 .* x)))
        s1 = @formula(sigma ~ 1)
        cases = [
            (TruncatedPoisson(), bf(@formula(y ~ x)), Float64[max(1, rand(rng, Distributions.Poisson(l))) for l in lam]),
            (NegBinomial2(), bf(@formula(y ~ x), s1),
             Float64[rand(rng, Distributions.NegativeBinomial(2.0, 2 / (2 + l))) for l in lam]),
            (Gamma(), bf(@formula(y ~ x), s1), [rand(rng, Distributions.Gamma(4.0, l / 4)) for l in lam]),
            (Beta(), bf(@formula(y ~ x), s1), [rand(rng, Distributions.Beta(8q, 8(1 - q))) for q in p]),
            (Student(), bf(@formula(y ~ x), s1), 0.3 .+ 0.5 .* x .+ rand(rng, Distributions.TDist(5), n)),
            (SkewNormal(), bf(@formula(y ~ x), s1), 0.3 .+ 0.5 .* x .+ rand(rng, Distributions.SkewNormal(0, 1, 3), n)),
            (Binomial(link = :probit), bf(@formula(y ~ x)), Float64[rand(rng) < q for q in p]),
        ]
        for (fam, form, y) in cases
            @testset "$(typeof(fam).name.name)" begin
                data = (; y, x)
                _check_predict_insample(drm(form, fam; data), data; rtol = 1e-7)
            end
        end
        yo = Float64[1 + (e > -0.6) + (e > 0.6) for e in 0.5 .* x .+ rand(rng, Distributions.Logistic(), n)]
        d = (; y = yo, x)
        _check_predict_insample(drm(bf(@formula(y ~ x)), CumulativeLogit(); data = d), d)
        # LogNormal: the median, and a location beyond exp(30)
        yl = exp.(35 .+ 0.4 .* x .+ 0.2 .* randn(rng, n))
        d = (; y = yl, x)
        fl = drm(bf(@formula(y ~ x), s1), LogNormal(); data = d)
        @test predict(fl) == predict(fl; type = :link) ≈ predict(fl, d)
        @test predict(fl; type = :mean) == fitted(fl)
        @test predict(fl; type = :median) ≈ predict(fl, d; type = :median)
        # an applied offset is part of the fitted rows
        d = (; y = Float64[rand(rng, Distributions.Poisson(2l)) for l in lam], x, off = fill(log(2.0), n))
        _check_predict_insample(drm(bf(@formula(y ~ x + offset(off))), Poisson(); data = d), d)
    end

    @testset "rows with a missing response are not returned" begin
        x = collect(range(-1, 1; length = 30))
        y = Union{Missing,Float64}[1 + 0.5v + 0.2sin(9v) for v in x]
        y[[4, 17]] .= missing
        d = (; y, x)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = d)
        used = .!ismissing.(y)
        @test length(predict(fit)) == nobs(fit) == 28
        @test predict(fit) ≈ predict(fit, d)[used]
        @test predict(fit; type = :link) ≈ predict(fit, d; type = :link)[used]
    end

    @testset "random effects: conditional on the fitted modes" begin
        rng = MersenneTwister(1388)
        G, m = 15, 10
        g = repeat(1:G, inner = m)
        x = randn(rng, G * m)
        b = 0.7 .* randn(rng, G)
        eta = 0.4 .+ 0.3 .* x .+ b[g]
        modes(fit) = fit.scales[:cond_fit_eta_re]
        s1 = @formula(sigma ~ 1)

        d = (; y = eta .+ 0.5 .* randn(rng, G * m), x, g)
        fit = drm(bf(@formula(y ~ x + (1 | g)), s1), Gaussian(); data = d)
        @test predict(fit) ≈ predict(fit, d) .+ ranef(fit)[:g][g]
        @test predict(fit) == predict(fit; type = :link) == predict(fit; type = :mean) == fitted(fit)

        d = (; y = Float64[rand(rng, Distributions.Poisson(exp(e))) for e in eta], x, g)
        fit = drm(bf(@formula(y ~ x + (1 | g))), Poisson(); data = d)
        @test predict(fit; type = :link) ≈ predict(fit, d; type = :link) .+ modes(fit) rtol = 1e-6
        @test predict(fit) == fitted(fit)

        d = (; y = exp.(eta .+ 0.5 .* randn(rng, G * m)), x, g)
        fit = drm(bf(@formula(y ~ x + (1 | g)), s1), LogNormal(); data = d)
        @test predict(fit) ≈ predict(fit, d) .+ modes(fit) rtol = 1e-6
        @test predict(fit; type = :mean) == fitted(fit)

        yo = Float64[1 + (e > 0) + (e > 1.2) for e in eta .+ rand(rng, Distributions.Logistic(), G * m)]
        d = (; y = yo, x, g)
        fit = drm(bf(@formula(y ~ x + (1 | g))), CumulativeLogit(); data = d)
        @test predict(fit) ≈ predict(fit, d) .+ modes(fit)
        @test maximum(abs, predict(fit) .- predict(fit, d)) > 0.1
        @test predict(fit; type = :mean) == fitted(fit)

        # the default sparse phylogenetic route stores the conditional mean itself
        phy = random_balanced_tree(16; branch_length = 0.3)
        sp = repeat(phy.leaf_names, inner = 4)
        xs = randn(rng, 64)
        d = (; y = 0.5 .* xs .+ repeat(randn(rng, 16), inner = 4) .+ 0.4 .* randn(rng, 64), x = xs, sp)
        fit = drm(bf(@formula(y ~ x + phylo(1 | sp)), s1), Gaussian(); data = d, tree = phy)
        @test predict(fit) == fitted(fit)
        @test maximum(abs, predict(fit) .- predict(fit, d)) > 0.1

        # a route that keeps no modes refuses by name; it never returns population values
        K = [0.5^abs(i - j) for i in 1:G, j in 1:G]
        d = (; y = Float64[rand(rng, Distributions.Poisson(exp(e))) for e in eta], x, g)
        fit = drm(bf(@formula(y ~ x + relmat(1 | g))), Poisson(); data = d, K = K)
        for type in (:response, :link, :mean)
            @test occursin("predict(fit, data)", _msg(() -> predict(fit; type)))
        end
    end

    @testset "random intercept with a missing response: $(typeof(fam).name.name)" for fam in
            (CumulativeLogit(), ZeroOneBeta())
        rng = MersenneTwister(1391)
        G, m = 12, 20
        n = G * m
        g = repeat(1:G, inner = m)
        x = randn(rng, n)
        eta = 0.2 .+ 0.5 .* x .+ 0.8 .* randn(rng, G)[g]
        y = Vector{Union{Missing,Float64}}(undef, n)
        if fam isa CumulativeLogit
            y .= [1.0 + (e > 0) + (e > 1.2) for e in eta .+ rand(rng, Distributions.Logistic(), n)]
        else
            q = 1 ./ (1 .+ exp.(-eta))
            y .= [rand(rng) < 0.15 ? Float64(rand(rng) < 0.5) :
                  rand(rng, Distributions.Beta(8v, 8(1 - v))) for v in q]
        end
        y[[3, 50]] .= missing
        used = .!ismissing.(y)
        d = (; y, x, g)
        fit = drm(bf(@formula(y ~ x + (1 | g))), fam; data = d)
        b = fit.scales[:cond_fit_eta_re]
        length(b) == n && (b = b[used])
        @test length(b) == nobs(fit) == n - 2
        @test maximum(abs, b) > 0.1
        @test length(predict(fit)) == nobs(fit)
        link = predict(fit, d; type = :link)[used] .+ b
        @test predict(fit; type = :link) ≈ link
        @test predict(fit) ≈ (fam isa CumulativeLogit ? link : 1 ./ (1 .+ exp.(-link)))
        @test predict(fit; type = :mean) == fitted(fit)
    end

    @testset "bivariate" begin
        rng = MersenneTwister(1389)
        x = randn(rng, 60)
        d = (; y1 = 1 .+ 0.5 .* x .+ randn(rng, 60), y2 = 0.2 .- 0.3 .* x .+ randn(rng, 60), x)
        form = bf(mu1 = @formula(y1 ~ x), mu2 = @formula(y2 ~ x))
        l = (; y1 = exp.(d.y1), y2 = exp.(d.y2), x)
        for (fam, dat) in ((Gaussian(), d), (LogNormal(), l)), type in (:response, :link)
            fit = drm(form, fam; data = dat)
            a, b = predict(fit; type), predict(fit, dat; type)
            @test keys(a) == keys(b)
            @test all(a[k] ≈ b[k] for k in keys(b))
        end
    end

    @testset "a link that cannot be recovered is refused" begin
        rng = MersenneTwister(1390)
        x = vcat(randn(rng, 100), 40.0)
        y = vcat(Float64[rand(rng) < 1 / (1 + exp(-v)) for v in x[1:100]], 1.0)
        d = (; y, x)
        fit = drm(bf(@formula(y ~ x)), Binomial(); data = d)
        @test predict(fit) ≈ predict(fit, d)
        @test predict(fit, d; type = :link)[end] > 20
        @test occursin("type = :link", _msg(() -> predict(fit; type = :link)))
    end

    @testset "refusals" begin
        N = 20
        x = randn(N)
        y = x .+ 0.1 .* randn(N)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = (; y, x))
        @test occursin("se = true", _msg(() -> predict(fit; se = true)))
        @test_throws ArgumentError predict(fit; type = :median)
        @test_throws ArgumentError predict(fit; type = :nope)
    end
end

end
