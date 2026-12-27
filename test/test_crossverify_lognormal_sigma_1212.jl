using DRModels, DelimitedFiles, Test, TOML

@testset "LogNormal random intercept and modeled sigma vs drmTMB" begin
    fixture = joinpath(@__DIR__, "fixtures", "crossverify_lognormal_sigma_1212")
    reference = TOML.parsefile(joinpath(fixture, "reference.toml"))
    rows = readdlm(joinpath(fixture, "data.csv"), ','; skipstart = 1)
    data = (y = Float64.(rows[:, 1]), x = Float64.(rows[:, 2]),
            z = Float64.(rows[:, 3]), g = String.(rows[:, 4]))
    formula = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ z))
    fit = drm(formula, LogNormal(); data, marginal = :Laplace)

    @test reference["drmtmb_version"] == "0.9.0"
    @test reference["drmtmb_git_sha"] == "8d950ba76517d6edf189fdf96404626fcf546e21"
    @test !reference["drmtmb_git_dirty"]
    @test reference["convergence"] == 0 && reference["positive_definite_hessian"]
    @test is_converged(fit)
    @test fit.marginal === :Laplace
    @test abs(loglik(fit) - reference["loglik"]) <= 1e-4

    block_names = Dict(fit.coefnames)
    block_indices = Dict(fit.blocks)
    coefficient_index = Dict{String,Int}()
    for parameter in (:mu, :sigma)
        for (name, index) in zip(block_names[parameter], block_indices[parameter])
            coefficient_index["$(parameter):$(name)"] = index
        end
    end
    names = reference["coefficient_names"]
    @test Set(keys(coefficient_index)) == Set(names)
    indices = [coefficient_index[name] for name in names]
    estimates = coef(fit)[indices]
    expected = reference["coefficients"]
    @test all(isfinite, estimates) && all(isfinite, expected)
    # Workflow G coefficient and covariance tolerances are elementwise.
    for i in eachindex(estimates, expected)
        actual, target = estimates[i], expected[i]
        @test abs(actual - target) <= max(1e-6, 1e-4 * max(abs(actual), abs(target)))
    end

    covariance = vcov(fit)[indices, indices]
    expected_covariance = reduce(vcat, permutedims.(reference["covariance_rows"]))
    @test all(isfinite, covariance) && all(isfinite, expected_covariance)
    for i in eachindex(covariance, expected_covariance)
        actual, target = covariance[i], expected_covariance[i]
        @test abs(actual - target) <= max(1e-8, 1e-3 * max(abs(actual), abs(target)))
    end

    newdata = (x = Float64.(reference["newdata_x"]), z = Float64.(reference["newdata_z"]))
    for type in (:link, :response)
        actual = predict_parameters(fit, newdata; type)[:sigma]
        target = reference["sigma_$(type)"]
        @test all(isfinite, actual) && all(isfinite, target)
        # Scorecard rule, pointwise on the same link and response scales.
        for i in eachindex(actual, target)
            @test abs(actual[i] - target[i]) <= 1e-6 + 1e-4 * max(abs(actual[i]), abs(target[i]))
        end
    end
end
