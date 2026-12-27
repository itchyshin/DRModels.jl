using DelimitedFiles, DRModels, Test, TOML

@testset "Beta random slope and scale regression vs drmTMB" begin
    dir = joinpath(@__DIR__, "fixtures", "crossverify_beta_slope_1212")
    columns, header = readdlm(joinpath(dir, "data.csv"), ','; header = true)
    @test vec(header) == ["y", "x", "z", "g"]
    data = (y = Float64.(columns[:, 1]), x = Float64.(columns[:, 2]),
            z = Float64.(columns[:, 3]), g = String.(columns[:, 4]))
    reference = TOML.parsefile(joinpath(dir, "reference.toml"))
    @test reference["drmTMB_git_sha"] == "8d950ba76517d6edf189fdf96404626fcf546e21"
    @test reference["max_gradient"] < 1e-6

    formula = bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ z))
    fit = drm(formula, DRModels.Beta(); data, marginal = :Laplace)
    @test is_converged(fit)
    @test fit.marginal === :Laplace
    @test abs(loglik(fit) - reference["loglik"]) <= 1e-4

    # Scorecard tolerance for matching named coefficients and public outputs.
    close(a, b) = isfinite(a) && isfinite(b) && abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
    for (block, key) in ((:mu, "mu"), (:sigma, "sigma_coef"))
        values = Dict(zip(Dict(fit.coefnames)[block], coef(fit, block)))
        @test keys(values) == keys(reference[key])
        for (name, value) in values
            @test close(value, reference[key][name])
        end
    end
    @test abs(only(coef(fit, :resd)) - reference["log_sd"]) <= 5e-3

    @testset "Population scale on new rows" begin
        grid = (x = Float64.(reference["grid_x"]), z = Float64.(reference["grid_z"]))
        scale = predict_parameters(fit, grid; type = :response)[:sigma]
        @test length(scale) == length(reference["sigma"])
        @test all(close.(scale, reference["sigma"]))
    end
end
