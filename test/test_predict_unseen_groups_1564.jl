# DRModels.jl#1564: `predict(fit, newdata)` stops on a missing or unfitted level in a grouping column of
# the predicted parameter, as drmTMB does. Leaving the column out gives the population-level value.
module TestPredictUnseenGroups1564

using CategoricalArrays, DRModels, StableRNGs, Statistics, Test
using DRModels: Gaussian, Poisson, Binomial, Gamma, Beta, NegBinomial2, LogNormal

_msg(f) = try; f(); "" catch e; e isa ArgumentError ? e.msg : rethrow(); end
_refuses(f, parts...) = (m = _msg(f); all(p -> occursin(p, m), parts))

const G, M = 8, 12
const N = G * M
function _data(seed)
    rng = StableRNG(seed)
    k = repeat(1:G, inner = M)
    x = randn(rng, N)
    b = 0.6 .* randn(rng, G)
    e = randn(rng, N)
    return (; rng, k, x, b, e, site = string.("s", k), eta = 0.3 .+ 0.4 .* x .+ b[k])
end

@testset "the examples of the issue" begin
    d = _data(1)
    y = d.eta .+ 0.5 .* d.e
    fit = drm(bf(@formula(y ~ x + (1 | site)), @formula(sigma ~ 1)), Gaussian(); data = (; y, d.x, d.site))
    pop = predict(fit, (; x = [0.0]))
    @test pop ≈ coef(fit, :mu)[1:1]
    @test predict(fit, (; x = [0.0], site = ["s3"])) == pop
    @test _refuses(() -> predict(fit, (; x = [0.0], site = ["D"])),
                   "`site`", "level(s) D not seen", "fitted levels: s1, s2", "leave `site` out")
    for f in (() -> predict(fit, (; x = 0.0, site = "D")),
              () -> predict(fit, (; x = [0.0, 1.0], site = "D")),     # one label beside vectors
              () -> predict(fit, Dict(:x => [0.0], :site => ["D"])),
              () -> predict(fit, (; x = [0.0], site = ["D"]); type = :link),
              () -> predict(fit, (; x = [0.0], site = ["D"]); type = :mean),
              () -> predict(fit, (; x = [0.0], site = ["D"]); se = true),
              () -> predict_parameters(fit, (; x = [0.0], site = ["D"])))
        @test _refuses(f, "level(s) D not seen")
    end
    @test _refuses(() -> predict(fit, (; x = [0.0, 0.0], site = ["s1", missing])), "`site`", "missing")

    # numeric ids: equal numbers are the same level
    fit = drm(bf(@formula(y ~ x + (1 | k)), @formula(sigma ~ 1)), Gaussian(); data = (; y, d.x, d.k))
    pop = predict(fit, (; x = [0.0]))
    @test predict(fit, (; x = [0.0], k = [3])) == predict(fit, (; x = [0.0], k = [3.0])) == pop
    for bad in (999, 0, -1, 2.5)
        @test _refuses(() -> predict(fit, (; x = [0.0], k = [bad])), "level(s) $bad not seen")
    end
    @test _refuses(() -> predict(fit, (; x = [0.0], k = [NaN])), "missing or non-finite")
end

# drmTMB compares labels by their text (`drm_id_labels`): ids read as text match integer ids.
@testset "labels of another type match by their text" begin
    d = _data(9)
    y = d.eta .+ 0.5 .* d.e
    form = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1))
    fitted(g) = drm(form, Gaussian(); data = (; y, d.x, g))
    fint, fstr = fitted(d.k), fitted(d.site)
    ffloat, fcat = fitted(Float64.(d.k)), fitted(categorical(d.site))
    accepts(fit, g) = predict(fit, (; x = [0.0], g)) == predict(fit, (; x = [0.0]))
    for g in (["3"], [3.0], [0x03], categorical(["3"]), Any["3"], "3")
        @test accepts(fint, g)
        @test accepts(ffloat, g)
    end
    for g in ([:s1], [SubString("s12", 1, 2)], categorical(["s1"]), :s1)
        @test accepts(fstr, g)
        @test accepts(fcat, g)
    end
    @test predict_parameters(fint, (; x = [0.0], g = ["3"])) == predict_parameters(fint, (; x = [0.0]))
    for (fit, g, shown) in ((fint, ["99"], "99"), (fint, ["3.5"], "3.5"), (fint, ["3", "s3"], "s3"),
                            (fint, [Symbol("99")], "99"), (fstr, [:s99], "s99"), (fstr, ["S1"], "S1"),
                            (fstr, [1], "1"), (fcat, categorical(["s99"]), "s99"))
        @test _refuses(() -> predict(fit, (; x = zeros(length(g)), g)), "level(s) $shown not seen")
    end
    # A whole number has one spelling, also when R wrote it as 1e+05.
    @test DRModels._newdata_group_label.((100000, 1.0e5, "1e+05", "100000")) == ntuple(_ -> "100000", 4)
    @test DRModels._newdata_group_label.((2.5, "2.5", "3.0", "s1", :s1)) == ("2.5", "2.5", "3.0", "s1", "s1")
end

@testset "every family that takes (1 | g)" begin
    d = _data(2)
    rng = d.rng
    D = DRModels.Distributions
    mu = exp.(d.eta); p = 1 ./ (1 .+ exp.(-d.eta))
    pos = [rand(rng, D.Gamma(4.0, m / 4)) for m in mu]
    unit = [clamp(rand(rng, D.Beta(6q, 6(1 - q))), 1e-4, 1 - 1e-4) for q in p]
    cnt = Float64[rand(rng, D.Poisson(m)) for m in mu]
    s = Float64[rand(rng, D.Binomial(5, q)) for q in p]
    y0 = [rand(rng) < 0.2 ? 0.0 : v for v in pos]
    z1 = [(u = rand(rng); u < 0.1 ? 0.0 : u < 0.2 ? 1.0 : v) for v in unit]
    ord = [clamp(round(Int, 2 + v + 0.5e), 1, 4) for (v, e) in zip(d.eta, d.e)]
    t = (; d.x, g = d.site, y = d.eta .+ 0.5 .* d.e, pos, unit, cnt, cnt1 = cnt .+ 1, s, f = 5 .- s, y0, z1, ord)
    cells = [
        (@formula(y ~ x + (1 | g)), Student()), (@formula(y ~ x + (1 | g)), SkewNormal()),
        (@formula(pos ~ x + (1 | g)), LogNormal()), (@formula(pos ~ x + (1 | g)), Gamma()),
        (@formula(unit ~ x + (1 | g)), Beta()), (@formula(z1 ~ x + (1 | g)), ZeroOneBeta()),
        (@formula(cnt ~ x + (1 | g)), Poisson()), (@formula(cnt ~ x + (1 | g)), NegBinomial2()),
        (@formula(cnt1 ~ x + (1 | g)), TruncatedNegBinomial2()),
        (@formula(cbind(s, f) ~ x + (1 | g)), Binomial()), (@formula(cbind(s, f) ~ x + (1 | g)), BetaBinomial()),
        (@formula(y0 ~ x + (1 | g)), Tweedie()), (@formula(ord ~ x + (1 | g)), CumulativeLogit()),
    ]
    for (form, fam) in cells
        @testset "$(nameof(typeof(fam)))" begin
            fit = drm(bf(form), fam; data = t, control = DRMControl(se = false))
            pop = predict(fit, (; x = [0.2]))
            @test predict(fit, (; x = [0.2], g = ["s2"])) == pop
            @test _refuses(() -> predict(fit, (; x = [0.2], g = ["new"])), "`g`", "level(s) new not seen")
            @test _refuses(() -> predict_parameters(fit, (; x = [0.2], g = ["new"])), "level(s) new not seen")
            @test predict_parameters(fit, (; x = [0.2]))[:mu] == predict_parameters(fit, (; x = [0.2], g = ["s2"]))[:mu]
        end
    end
end

@testset "only the grouping terms of the predicted parameter" begin
    d = _data(3)
    y = d.eta .+ exp.(-0.7 .+ 0.4 .* randn(d.rng, G)[d.k]) .* d.e
    t = (; y, d.x, d.k, pos = exp.(y), h = repeat(1:4, outer = N ÷ 4))
    # `k` groups `sigma` only: the mean ignores it, the `sigma` prediction does not.
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1 + (1 | k))), Gaussian(); data = t)
    nd = (; x = [0.0], k = [99])
    @test predict(fit, nd) == predict(fit, (; x = [0.0]))
    @test predict(fit, nd; type = :mean) == predict(fit, (; x = [0.0]))
    @test _refuses(() -> predict_parameters(fit, nd), "a grouping column of `sigma`", "99")
    # The LogNormal response mean is built from `mu` and `sigma`.
    @test DRModels._predicted_dpars(fit, :mean) == (:mu, :zi, :hu, :zoi, :coi)
    fln = drm(bf(@formula(pos ~ x), @formula(sigma ~ 1)), LogNormal(); data = t)
    @test :sigma in DRModels._predicted_dpars(fln, :mean) && DRModels._predicted_dpars(fln, :response) == (:mu,)
    # Two grouping columns of the mean are both checked.
    fit2 = drm(bf(@formula(y ~ x + (1 | k) + (1 | h)), @formula(sigma ~ 1)), Gaussian(); data = t)
    @test length(predict(fit2, (; x = [0.0], k = [1], h = [4]))) == 1
    @test _refuses(() -> predict(fit2, (; x = [0.0], k = [1], h = [5])), "`h`", "level(s) 5 not seen")
    @test _refuses(() -> predict(fit2, (; x = [0.0], k = [9], h = [1])), "`k`", "level(s) 9 not seen")
end

@testset "a grouping column that is also a predictor" begin
    d = _data(4)
    yr = 2000 .+ d.k
    y = d.eta .+ 0.03 .* d.k .+ 0.5 .* d.e
    t = (; y, d.x, yr, f = string.(yr))
    nd = (; x = [0.0, 0.0], yr = [2004.5, 2012.0])
    fit = drm(bf(@formula(y ~ x + yr + (1 | yr)), @formula(sigma ~ 1)), Gaussian(); data = t)
    b = coef(fit, :mu)
    @test predict(fit, nd) ≈ b[1] .+ b[3] .* nd.yr
    @test _msg(() -> predict(fit, (; x = [0.0], yr = [missing]))) != ""
    # Another parameter reads the column as a number: one table serves both.
    fit = drm(bf(@formula(y ~ x + (1 | yr)), @formula(sigma ~ yr)), Gaussian(); data = t)
    @test predict(fit, nd) == predict(fit, (; x = [0.0, 0.0]))
    @test all(isfinite, predict_parameters(fit, nd)[:sigma])
    @test _refuses(() -> predict(fit, (; x = [0.0], yr = [missing])), "a grouping column of `mu`", "missing")
    # Another parameter reads it as a factor: no value at a new level either.
    fit = drm(bf(@formula(y ~ x + (1 | f)), @formula(sigma ~ f)), Gaussian(); data = t)
    @test _refuses(() -> predict(fit, (; x = [0.0], f = ["2012"])), "a grouping column of `mu`", "2012")
    @test _refuses(() -> predict(fit, (; x = [0.0], f = [2012])), "a grouping column of `mu`", "2012")
    @test length(predict(fit, (; x = [0.0], f = ["2003"]))) == 1
end

@testset "only levels on rows the fit used" begin
    d = _data(5)
    base = d.eta .+ 0.5 .* d.e
    cnt = Float64[rand(d.rng, DRModels.Distributions.Poisson(exp(v))) for v in d.eta]
    for (y, fam) in ((base, Gaussian()), (cnt, Poisson()))
        t = (; y = [y; missing; missing; 1.0], x = [d.x; 0.1; 0.2; missing], g = [d.site; "noy"; "noy"; "nox"])
        fit = @test_logs (:warn,) (:warn,) match_mode = :any drm(bf(@formula(y ~ x + (1 | g))), fam; data = t)
        @test nobs(fit) == N
        for lost in ("noy", "nox")
            @test _refuses(() -> predict(fit, (; x = [0.0], g = [lost])), "level(s) $lost not seen", "fitted levels: s1")
        end
    end
    # The package still predicts for the rows of the fit itself, with the group that has no response.
    obs = (; y = [cnt; missing; missing], x = [d.x; 0.1; 0.2], g = [d.site; "noy"; "noy"])
    fit = @test_logs (:warn,) match_mode = :any drm(bf(@formula(y ~ x + (1 | g))), Poisson(); data = obs)
    draw = DRModels._marginal_simulator(fit, obs)
    @test draw !== nothing && count(isnan, draw(StableRNG(7))) == 2
end

@testset "structured, temporal and bivariate terms" begin
    d = _data(6)
    y = d.eta .+ 0.5 .* d.e
    y2 = 0.2 .+ d.b[d.k] .+ randn(d.rng, N)
    t = (; y, y2, d.x, g = d.site, occ = repeat(1:M, outer = G))
    K = 0.7 .* [i == j for i in 1:G, j in 1:G] .+ 0.3
    xy = hcat(cos.(1:G), sin.(1:G))
    tree = "(((s1:1,s2:1):1,(s3:1,s4:1):1):1,((s5:1,s6:1):1,((s7:1,s8:1):0.5,tip:1.5):0.5):1);"
    sig = @formula(sigma ~ 1)
    fits = [
        "relmat" => drm(bf(@formula(y ~ x + relmat(1 | g)), sig), Gaussian(); data = t, K),
        "animal" => drm(bf(@formula(y ~ x + animal(1 | g)), sig), Gaussian(); data = t, A = K, ids = unique(t.g)),
        "spatial" => drm(bf(@formula(y ~ x + spatial(1 | g)), sig), Gaussian(); data = t, coords = xy),
        "phylo" => drm(bf(@formula(y ~ x + phylo(1 | g)), sig), Gaussian(); data = t, tree),
        "temporal" => drm(bf(@formula(y ~ x + temporal(1 | g, occ, ar1)), sig), Gaussian(); data = t),
    ]
    for (kind, fit) in fits
        @testset "$kind" begin
            pop = predict(fit, (; x = [0.0]))
            @test predict(fit, (; x = [0.0], g = ["s2"], occ = [99])) == pop   # the time is not a group
            # A tree tip without data was not fitted.
            @test _refuses(() -> predict(fit, (; x = [0.0], g = ["tip"], occ = [1])), "level(s) tip not seen")
        end
    end
    biv = drm(bf(mu1 = @formula(y ~ x + (1 | p | g)), mu2 = @formula(y2 ~ x + (1 | p | g)),
                 sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1)),
              Gaussian(); data = t)
    nd = (; x = [0.0], g = ["new"])
    @test predict(biv, (; x = [0.0], g = ["s1"])) == predict(biv, (; x = [0.0]))
    @test _refuses(() -> predict(biv, nd), "a grouping column of `mu1`", "level(s) new not seen")
    @test _refuses(() -> predict_parameters(biv, nd), "level(s) new not seen")
    @test rho12(biv, nd) == rho12(biv, (; x = [0.0]))      # `rho12` has no grouping term
end

@testset "sd(g) ~ z: each row is its own group when the column is left out" begin
    d = _data(8)
    z = randn(d.rng, G)[d.k]
    y = 0.3 .+ 0.4 .* d.x .+ exp.(-0.4 .+ 0.5 .* z) .* d.b[d.k] ./ 0.6 .+ 0.4 .* d.e
    pos = exp.(y); y0 = [rand(d.rng) < 0.15 ? 0.0 : v for v in pos]
    t = (; y, pos, y0, d.x, z, g = d.site)
    # Same `z` in two rows and two values of `z` that no group has.
    nd = (; x = [0.0, 1.0, 2.0], z = [0.5, 0.5, -1.0])
    for (form, fam) in ((@formula(y ~ x + (1 | g)), Gaussian()), (@formula(pos ~ x + (1 | g)), Gamma()),
                        (@formula(y0 ~ x + (1 | g)), Tweedie()))
        fit = drm(bf(form, @formula(sigma ~ 1), @formula(sd(g) ~ z)), fam; data = t)
        a = coef(fit, :sd)
        out = predict_parameters(fit, nd)
        @test out[:sd] ≈ exp.(a[1] .+ a[2] .* nd.z)
        @test out[:sd] ≈ predict_parameters(fit, merge(nd, (; g = ["s1", "s1", "s2"])))[:sd]
        @test all(isfinite, predict_parameters(fit, nd; se = true)[:sd].se)
        @test _refuses(() -> predict_parameters(fit, merge(nd, (; g = ["s1", "s1", "new"]))), "level(s) new not seen")
    end
end

@testset "the grouping column of an SD formula that no random term names" begin
    # `phylo_interaction(1 | host & pollinator)` with `sd(pair, …)`: `pair` is only in the SD formula.
    rng = StableRNG(10)
    tree(p) = "(($(p)1:0.5,$(p)2:0.5):0.5,($(p)3:0.5,$(p)4:0.5):0.5);"
    cell = repeat(1:16, inner = 12)
    host = string.("h", (cell .- 1) .÷ 4 .+ 1)
    pollinator = string.("p", (cell .- 1) .% 4 .+ 1)
    pair = string.(host, "_", pollinator)
    x, z, b = randn(rng, 192), randn(rng, 16)[cell], randn(rng, 16)[cell]
    s = Float64.(rand(rng, 192) .< 1 ./ (1 .+ exp.(-(0.2 .+ 0.3 .* x .+ exp.(0.3 .* z) .* b))))
    t = (; s, f = 1 .- s, x, z, host, pollinator, pair)
    fit = drm(bf(@formula(cbind(s, f) ~ x + phylo_interaction(1 | host & pollinator)),
                 @formula(sd(pair, phylogenetic_interaction) ~ z)),
              Binomial(); data = t, tree1 = tree("h"), tree2 = tree("p"), g_tol = 1e-5, se = false)
    nd = (; x = [0.0], z = [0.5], host = ["h1"], pollinator = ["p2"], pair = ["h1_p2"])
    pop = predict_parameters(fit, (; x = [0.0], z = [0.5]))
    @test keys(pop) == Set([:mu, :sd])
    @test predict_parameters(fit, nd) == pop
    bad = merge(nd, (; pair = ["zz"]))
    @test _refuses(() -> predict_parameters(fit, bad), "`pair`", "`sd(pair, phylogenetic_interaction)`",
                   "level(s) zz not seen")
    @test _refuses(() -> predict_parameters(fit, merge(nd, (; pair = [missing]))), "`pair`", "missing")
    @test predict(fit, bad) == predict(fit, nd)      # the mean does not use `pair`
    for lost in ((; host = ["h9"]), (; pollinator = ["p9"])), f in (predict, predict_parameters)
        @test _refuses(() -> f(fit, merge(nd, lost)), "a grouping column of `mu`", "9 not seen")
    end
end

end # module
