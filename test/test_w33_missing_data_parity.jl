using Test
using DRModels

@testset "Gaussian response inclusion requires complete predictors on every row" begin
    f = bf(@formula(y ~ x))
    ctl = miss_control(response = "include", predictor = "fail")
    data = (y = [2.0, NaN, 1.0, 4.0, 3.0, 6.0],
            x = [1.0, NaN, 3.0, 4.0, 5.0, 6.0])

    # The observed-only design check skips row 2. The inclusion policy must catch it.
    @test_throws ArgumentError DRModels._univariate_response_policy(f, (; data, missing = ctl))
    @test_throws ArgumentError drm(f, Gaussian(); data = data, missing = ctl)

    # Count rows once across predictors, including both NA representations.
    mixed = merge(data, (z = Union{Missing,Float64}[1, missing, NaN, 4, 5, 6],))
    err = try
        DRModels._refuse_missing_predictor_rows(bf(@formula(y ~ x + z)), mixed)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test err isa ArgumentError && occursin("2 rows have a missing predictor value", err.msg)

    # R's complete.cases leaves infinities to separate finite-value checks.
    clean = merge(data, (x = collect(1.0:6.0), unused = fill(NaN, 6)))
    @test DRModels._refuse_missing_predictor_rows(f, clean) === nothing
    @test DRModels._refuse_missing_predictor_rows(f, merge(clean, (x = [Inf, -Inf, 3, 4, 5, 6],))) === nothing
end
