# Native drmTMB versus explicit Julia Laplace for a Student-t random-intercept
# model with predictors for both scale and degrees of freedom.
using DRModels, Test, TOML

function _crossverify_student_csv(path)
    lines = readlines(path)
    names = Symbol.(split(first(lines), ','))
    rows = split.(lines[2:end], ',')
    columns = map(enumerate(names)) do (index, name)
        name === :g ? String[row[index] for row in rows] :
            Float64[parse(Float64, row[index]) for row in rows]
    end
    return NamedTuple{Tuple(names)}(Tuple(columns))
end

# Same elementwise rule as Workflow G (test/parity/compare.jl).
_crossverify_student_close(a, b) = isapprox(a, b; rtol = 1e-4, atol = 1e-6)

@testset "Student-t (1 | g), sigma ~ z, nu ~ w against native drmTMB" begin
    fixture = joinpath(@__DIR__, "fixtures", "crossverify_student_nu_1212")
    ref = TOML.parsefile(joinpath(fixture, "reference.toml"))
    d = _crossverify_student_csv(joinpath(fixture, "data.csv"))
    nd = _crossverify_student_csv(joinpath(fixture, "newdata.csv"))
    formula = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ z), @formula(nu ~ w))
    fit = drm(formula, Student(); data = d, marginal = :Laplace)

    @testset "Same fitted Laplace target" begin
        @test ref["max_gradient"] < 1e-6
        @test fit.marginal === :Laplace
        @test is_converged(fit)
        @test nobs(fit) == length(d.y)
        @test abs(loglik(fit) - ref["loglik"]) <= 1e-4
        @test _crossverify_student_close(log(re_sd(fit)[:g]), ref["log_sd"])
        estimates = vcat(coef(fit, :mu), coef(fit, :sigma), coef(fit, :nu))
        @test all(_crossverify_student_close.(estimates, ref["coefficients"]))
    end

    @testset "Wald endpoints by parameter and coefficient name" begin
        fixed = filter(row -> row.param in (:mu, :sigma, :nu),
                       confint(fit; method = :wald, level = 0.95))
        intervals = Dict(string(row.param, ':', row.coef) => row for row in fixed)
        @test length(fixed) == length(intervals) == length(ref["terms"])
        @test Set(keys(intervals)) == Set(ref["terms"])
        for (i, term) in enumerate(ref["terms"])
            @testset "$term" begin
                interval = intervals[term]
                @test _crossverify_student_close(interval.lower, ref["wald_lower"][i])
                @test _crossverify_student_close(interval.upper, ref["wald_upper"][i])
            end
        end
    end

    @testset "New-data degrees of freedom" begin
        link = predict_parameters(fit, nd; type = :link)[:nu]
        response = predict_parameters(fit, nd; type = :response)[:nu]
        @test all(_crossverify_student_close.(link, ref["nu_link"]))
        @test all(_crossverify_student_close.(response, ref["nu_response"]))
        @test all(2.1 .< response .< 100)
        @test response ≈ 2 .+ exp.(link) atol = 1e-12 rtol = 0
    end
end
