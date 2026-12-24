using DRModels, DelimitedFiles, Test, TOML

@testset "LogNormal random slope and modeled sigma: conditional residuals vs drmTMB" begin
    fixture = joinpath(@__DIR__, "fixtures", "crossverify_lognormal_slope_1212")
    reference = TOML.parsefile(joinpath(fixture, "reference.toml"))
    rows = readdlm(joinpath(fixture, "data.csv"), ','; skipstart = 1)
    data = (y = Float64.(rows[:, 1]), x = Float64.(rows[:, 2]),
            z = Float64.(rows[:, 3]), g = String.(rows[:, 4]))
    formula = bf(@formula(y ~ x + (0 + x | g)), @formula(sigma ~ z))
    # The default slope route integrates the Gaussian model for log(y) exactly.
    fit = drm(formula, LogNormal(); data)

    @test reference["drmtmb_version"] == "0.9.0"
    @test reference["drmtmb_git_sha"] == "8d950ba76517d6edf189fdf96404626fcf546e21"
    @test !reference["drmtmb_git_dirty"]
    @test reference["convergence"] == 0 && reference["positive_definite_hessian"]
    @test is_converged(fit)
    @test abs(loglik(fit) - reference["loglik"]) <= 1e-4

    names = Dict(fit.coefnames)
    estimates = Dict("$(p):$(name)" => estimate for p in (:mu, :sigma)
                     for (name, estimate) in zip(names[p], coef(fit, p)))
    reference_names = reference["coefficient_names"]
    @test Set(keys(estimates)) == Set(reference_names)
    for (name, target) in zip(reference_names, reference["coefficients"])
        actual = estimates[name]
        @test isfinite(actual) && isfinite(target) &&
              abs(actual - target) <= max(1e-6, 1e-4 * max(abs(actual), abs(target)))
    end

    conditional_fit = fitted(fit; re = :conditional)
    conditional_residual = residuals(fit; type = :response, re = :conditional)
    zero_residual = residuals(fit; type = :response, re = :zero)
    @test maximum(abs.(conditional_residual .- zero_residual)) > 0.05

    expected = readdlm(joinpath(fixture, "reference_rows.csv"), ','; skipstart = 1)
    @test size(expected) == (length(data.y), 2)
    @testset "$extractor" for (extractor, actual, target) in (
        ("conditional fitted", conditional_fit, expected[:, 1]),
        ("conditional response residuals", conditional_residual, expected[:, 2]),
    )
        @test length(actual) == length(target)
        # Scorecard's pointwise tolerance applies on the response scale.
        for i in eachindex(actual, target)
            a, b = actual[i], target[i]
            @test isfinite(a) && isfinite(b) && abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
        end
    end
end
