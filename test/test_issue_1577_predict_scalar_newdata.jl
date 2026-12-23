# DRModels.jl#1577: scalar predictors in `newdata` are one row, `(; x = 0.0)` as `(; x = [0.0])`
module TestIssue1577PredictScalarNewdata

using DRModels, Random, Test

_msg(f) = try; f(); "" catch e; e isa ArgumentError ? e.msg : rethrow(); end

@testset "issue 1577: predict scalar covariate columns" begin
    rng = MersenneTwister(1)
    n = 50
    x = randn(rng, n)
    y = randn(rng, n)
    fit = drm(bf(@formula(y ~ 1 + x), @formula(sigma ~ 1)), Gaussian(); data = (; y, x))
    pred_vec = predict(fit, (; x = [0.0]))
    pred_scl = predict(fit, (; x = 0.0))
    @test length(pred_scl) == 1
    @test isapprox(pred_scl[1], pred_vec[1]; atol = 1e-10)
    pp_vec = predict_parameters(fit, (; x = [0.0]))
    pp_scl = predict_parameters(fit, (; x = 0.0))
    @test length(pp_scl[:mu]) == 1
    @test isapprox(pp_scl[:mu][1], pp_vec[:mu][1]; atol = 1e-10)

    @test predict(fit, (; n = 160, x = 0.5)) ≈ predict(fit, (; x = [0.5]))
    @test simulate(fit; newdata = (; x = 0.5), rng = MersenneTwister(2)) ==
          simulate(fit; newdata = (; x = [0.5]), rng = MersenneTwister(2))
end

@testset "issue 1577: a scalar beside vector columns" begin
    rng = MersenneTwister(3)
    n = 60
    x, z = randn(rng, n), randn(rng, n)
    g = repeat(1:6, inner = 10)
    y = 0.5 .* x .+ 0.2 .* z .+ randn(rng, 6)[g] .+ 0.5 .* randn(rng, n)
    fit = drm(bf(@formula(y ~ x + z + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = (; y, x, z, g))
    for f in (() -> predict(fit, (; x = [0.0, 1.0], z = 0.5)),
              () -> predict_parameters(fit, (; z = 0.5, x = [0.0, 1.0])),
              () -> simulate(fit; newdata = (; x = [0.0, 1.0], z = 0.5)))
        msg = _msg(f)
        @test occursin("`z` is a single value", msg)
        @test occursin("one value per row", msg)
    end
    # The response, a grouping label and metadata are not predictors: still ignored.
    p = predict(fit, (; x = [0.0, 1.0], z = [0.5, 0.5]))
    @test predict(fit, (; y = 1.0, n = 2, g = 1, x = [0.0, 1.0], z = [0.5, 0.5])) == p
end

@testset "issue 1577: other methods that read newdata" begin
    rng = MersenneTwister(4)
    n = 80
    x = randn(rng, n)
    yt = [rand(rng) < 0.25 ? 0.0 : exp(0.3 + 0.3xi) * (0.3 + rand(rng)) for xi in x]
    ft = drm(bf(@formula(yt ~ x), @formula(sigma ~ 1)), Tweedie(); data = (; yt, x))
    @test predict_parameters(ft, (; x = 0.5)) == predict_parameters(ft, (; x = [0.5]))
    @test predict_parameters(ft, (; n = 2, x = [0.5, 1.0])) == predict_parameters(ft, (; x = [0.5, 1.0]))
    @test occursin("`x` is a single value", _msg(() -> predict_parameters(ft, (; x = 0.5, w = [1.0, 2.0]))))

    s = [rand(rng, 0:5) for _ in 1:n]
    fl = 5 .- s
    fb = drm(bf(@formula(cbind(s, fl) ~ x)), Binomial(); data = (; s, fl, x))
    @test simulate(fb; newdata = (; x = 0.5, trials = 10), rng = MersenneTwister(5)) ==
          simulate(fb; newdata = (; x = [0.5], trials = [10]), rng = MersenneTwister(5))

    G = 40
    id = repeat(1:G, inner = 6)
    zg = randn(rng, G)
    z = zg[id]
    y = 0.3 .* z .+ (exp.(-0.4 .+ 0.3 .* zg) .* randn(rng, G))[id] .+ 0.5 .* randn(rng, 6G)
    fr = drm(bf(@formula(y ~ z + (1 | id)), @formula(sigma ~ 1), @formula(sd(id) ~ z)),
             Gaussian(); data = (; y, z, id))
    @test repeatability(fr, (; z = 0.5)).estimate == repeatability(fr, (; z = [0.5])).estimate
end

end
