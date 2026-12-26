module TestW20BCumulativePredictKwargParity

using DRModels, Random, Test

function check_location(fit, nd, eta, expected_se)
    for type in (:link, :response)
        @test predict(fit, nd; type) ≈ eta
        @test predict_parameters(fit, nd; type)[:mu] ≈ eta
        pred = predict(fit, nd; type, se = true)
        params = predict_parameters(fit, nd; type, se = true)
        @test collect(keys(params)) == [:mu]
        @test pred.prediction ≈ eta
        @test params[:mu].value ≈ eta
        @test pred.se ≈ expected_se
        @test params[:mu].se ≈ expected_se
    end
end

@testset "CumulativeLogit location design and keyword parity" begin
    rng = Random.Xoshiro(20261226)
    n = 240
    data = (; y = rand(rng, 1:3, n), x = randn(rng, n),
            f = repeat(["a", "b", "c"], n ÷ 3), z = 0.2 .* randn(rng, n))
    fit = drm(bf(@formula(y ~ x + f + offset(z))), CumulativeLogit(); data)
    nd = (; x = [-1.0, 0.5], f = ["c", "b"], z = [0.4, -0.2])
    # Training reference level "a" is absent. The offset adds no variance.
    X = [-1.0 0 1; 0.5 1 0]
    eta = X * coef(fit, :mu) + nd.z
    V = vcov(fit)[1:3, 1:3]
    expected_se = sqrt.(vec(sum((X * V) .* X; dims = 2)))
    check_location(fit, nd, eta, expected_se)
    check_location(fit, (; nd..., y = ["low", "high"]), eta, expected_se)

    nullfit = drm(bf(@formula(y ~ 1)), CumulativeLogit(); data)
    check_location(nullfit, (; x = nd.x), zeros(2), zeros(2))
    check_location(nullfit, (; y = [:low, :high]), zeros(2), zeros(2))

    rhs = Dict(nullfit.formula.forms)[:mu]
    args = (nullfit, :y, rhs, (; y = zeros(2)), :mu, nullfit.formula.schema_cache, nothing)
    # Keyword calls can silently fall back to the generic method. Check the specialization.
    @test :drop_intercept in Base.kwarg_decl(which(DRModels._predict_design, typeof(args)))
    @test DRModels._predict_design(args...) == (zeros(2, 0), zeros(2))
    @test DRModels._predict_design(args...; drop_intercept = true) == (zeros(2, 0), zeros(2))
    @test_throws ArgumentError DRModels._predict_design(args...; drop_intercept = false)
end

end
