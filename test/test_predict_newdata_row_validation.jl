# #1559 / #1560: predict and simulate must refuse zero-row or ragged `newdata`
# before design construction, not with a raw matmul DimensionMismatch.
using DRModels
using Test
using Random
using StatsModels: @formula

@testset "#1559 zero-row newdata" begin
    Random.seed!(261126)
    n = 25
    x = randn(n)
    y = randn(n)
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Gaussian(); data = (; y, x))
    nd = (; x = Float64[])
    @test_throws ArgumentError predict(fit, nd)
    err = try
        predict(fit, nd)
    catch e
        e
    end
    @test occursin("no rows", sprint(showerror, err))
    @test_throws ArgumentError simulate(fit; newdata = nd, nsim = 1)
end

@testset "#1560 ragged vector columns in newdata" begin
    Random.seed!(3126)
    n = 25
    x = randn(n)
    y = randn(n)
    id = randn(n)
    fit = drm(bf(@formula(y ~ x + id), @formula(sigma ~ 1)), Gaussian(); data = (; y, x, id))
    # Scalar metadata is ignored (#1548). A vector the formula does not read
    # (a group-level column on the fit table) is not a prediction row. A length
    # mismatch has to be between columns the formula uses.
    nd_ok = (; x = [0.5, 1.0], id = [0.25, -0.5], n = 1, zgroup = [1.0])
    @test length(predict(fit, nd_ok)) == 2
    @test length(predict_parameters(fit, nd_ok)[:mu]) == 2
    nd_bad = (; x = [0.5, 1.0], id = [1.0])
    err = try
        predict(fit, nd_bad)
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("2 row", msg)
    @test occursin("`id` has 1", msg)
    @test_throws ArgumentError simulate(fit; newdata = nd_bad, nsim = 1)
end

@testset "#1559 / #1560 columns the formula does not use" begin
    Random.seed!(1561)
    n = 25
    x, id, y = randn(n), randn(n), randn(n)
    # An intercept-only fit uses no column of `newdata`: any vector gives the row count.
    f0 = drm(bf(@formula(y ~ 1), @formula(sigma ~ 1)), Gaussian(); data = (; y))
    nd0 = (; w = [0.5, 1.0])
    @test predict(f0, nd0) == fill(coef(f0, :mu)[1], 2)
    @test length(predict_parameters(f0, nd0)[:sigma]) == 2
    @test length(simulate(f0; newdata = nd0)) == 2
    # An unused column of another length is dropped wherever it stands.
    fit = drm(bf(@formula(y ~ x + id), @formula(sigma ~ 1)), Gaussian(); data = (; y, x, id))
    nd = (; x = [0.5, 1.0], id = [0.25, -0.5])
    first_unused = merge((; zgroup = [1.0]), nd)
    @test predict(fit, first_unused) == predict(fit, nd)
    @test predict_parameters(fit, first_unused) == predict_parameters(fit, nd)
    @test length(simulate(fit; newdata = first_unused)) == 2
    # One empty formula column is a mismatch, not an empty table.
    @test_throws "`x` has 0" predict(fit, (; x = Float64[], id = [1.0, 2.0]))
end

@testset "#1559 / #1560 Tweedie predict_parameters" begin
    Random.seed!(1562)
    n = 80
    x, z = randn(n), randn(n)
    yt = [rand() < 0.25 ? 0.0 : exp(0.3 + 0.3xi) * (0.3 + rand()) for xi in x]
    fit = drm(bf(@formula(yt ~ x + z), @formula(sigma ~ 1)), Tweedie(); data = (; yt, x, z))
    nd = (; x = [0.0, 1.0], z = [1.0, 2.0])
    @test_throws "no rows" predict_parameters(fit, (; x = Float64[], z = Float64[]))
    @test_throws "`z` has 1" predict_parameters(fit, (; x = [0.0, 1.0], z = [1.0]))
    @test predict_parameters(fit, merge((; w = [1.0]), nd)) == predict_parameters(fit, nd)
end
