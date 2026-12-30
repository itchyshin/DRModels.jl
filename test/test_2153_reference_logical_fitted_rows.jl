# refs #2153 (prediction_grid holds a logical predictor at its first observed value),
# #2156 (centile_data takes its reference values from the rows the fit used).
using DRModels
using Test
using Statistics: mean

@testset "prediction_grid holds a logical column at its first observed value (#2153)" begin
    # equal means, different first values
    g = prediction_grid((; a = Bool[true, false, true], b = Bool[false, true, true],
                           k = [0, 1, 1]), x = [0.0, 1.0])
    @test g.a == [true, true]
    @test g.b == [false, false]
    @test eltype(g.a) === Bool
    @test g.k == fill(mean([0, 1, 1]), 2)          # numeric columns still averaged
    @test prediction_grid((; a = BitVector([true, false, false]))).a == [true]

    m = prediction_grid((; a = Union{Missing,Bool}[missing, true, false],
                           b = Union{Missing,Bool}[missing, false, true]))
    @test m.a == [true]
    @test m.b == [false]
    # no observed value: `missing`, as before
    @test isequal(prediction_grid((; a = Union{Missing,Bool}[missing, missing])).a, [missing])
end

# The dropped-first-row mtcars data of #2156: y = mpg, x = wt, flag = am == 1. Row 1 is an
# automatic car with a missing response; the manual cars follow, then the automatics.
const _Y2156 = [missing, 21, 21, 22.8, 32.4, 30.4, 33.9, 27.3, 26, 30.4, 15.8, 19.7, 15, 21.4,
    21.4, 18.7, 18.1, 14.3, 24.4, 22.8, 19.2, 17.8, 16.4, 17.3, 15.2, 10.4, 10.4, 14.7, 21.5,
    15.5, 15.2, 13.3, 19.2]
const _X2156 = [3.215, 2.62, 2.875, 2.32, 2.2, 1.615, 1.835, 1.935, 2.14, 1.513, 3.17, 2.77,
    3.57, 2.78, 3.215, 3.44, 3.46, 3.57, 3.19, 3.15, 3.44, 3.44, 4.07, 3.73, 3.78, 5.25,
    5.424, 5.345, 2.465, 3.52, 3.435, 3.84, 3.845]
const _FLAG2156 = vcat(false, fill(true, 13), fill(false, 19))

@testset "centile_data matches drmTMB when the first row is dropped (#2156)" begin
    data = (; y = _Y2156, x = _X2156, flag = _FLAG2156)
    fit = drm(bf(@formula(y ~ x + flag)), Gaussian(); data)
    @test nobs(fit) == 32
    d = centile_data(fit, data; covariate = :x, n = 5, prob = [0.1, 0.5, 0.9])
    @test d.reference.flag === true
    # drmTMB d5e3dd10, values recorded in #2156
    @test d.value[1:5] ≈ [25.419643526, 20.185932134, 14.952220741, 9.718509349,
                          4.484797957] atol = 1e-5
end

# Rows the fit drops must not set any reference value or the covariate range. The expected
# result is the one from the data with those rows removed beforehand.
@testset "centile_data ignores rows the fit dropped (#2156)" begin
    n = 40
    x = Union{Missing,Float64}[range(-1.0, 1.0; length = n);]
    z = Union{Missing,Float64}[sin.(1:n);]
    flag = vcat(fill(false, 2), fill(true, 18), fill(false, 20))
    site = vcat(["a", "a"], repeat(["b", "c"], 19))
    y = Union{Missing,Float64}[0.4 + 0.7 * x[i] + 0.3 * z[i] + 1.5 * flag[i] +
                              0.5 * (site[i] == "c") + cos(i) for i in 1:n]
    y[1] = missing                    # dropped: missing response
    y[2] = NaN                        # dropped: NaN response
    x[1] = 25.0                       # outside the fitted range
    z[1] = 100.0                      # would move the mean of `z`
    fit = drm(bf(@formula(y ~ x + z + flag + site), @formula(sigma ~ 1)), Gaussian();
              data = (; y, x, z, flag, site))
    d = centile_data(fit, (; y, x, z, flag, site); covariate = :x, n = 4, prob = [0.5])
    keep = 3:n
    kept = (; y = Float64.(y[keep]), x = Float64.(x[keep]), z = Float64.(z[keep]),
              flag = flag[keep], site = site[keep])
    e = centile_data(fit, kept; covariate = :x, n = 4, prob = [0.5])
    @test d.reference.flag === true
    @test d.reference.site == "b"     # level "a" is only on dropped rows
    @test d.reference.z ≈ mean(kept.z)
    @test d.x == e.x
    @test d.value ≈ e.value
end

@testset "centile_data ignores a row dropped for a missing predictor (#2156)" begin
    n = 30
    x = range(-1.0, 1.0; length = n)
    z = Union{Missing,Float64}[cos.(1:n);]
    z[1] = missing
    flag = vcat(false, fill(true, 14), fill(false, 15))
    y = [0.2 + x[i] + 1.5 * flag[i] + sin(3i) for i in 1:n]
    data = (; y, x, z, flag)
    fit = drm(bf(@formula(y ~ x + z + flag)), Gaussian(); data)
    @test nobs(fit) == n - 1
    d = centile_data(fit, data; covariate = :x, n = 3, prob = [0.5])
    @test d.reference.flag === true
    @test d.reference.z ≈ mean(skipmissing(z))
end

@testset "centile_data skips a leading missing logical value (#2153)" begin
    n = 30
    x = collect(range(-1.0, 1.0; length = n))
    flag = Union{Missing,Bool}[missing; true; fill(false, n - 2)]
    y = [0.2 + x[i] + 0.5 * (i == 2) + sin(3i) for i in 1:n]
    data = (; y, x, flag)
    fit = drm(bf(@formula(y ~ x + flag)), Gaussian(); data)
    d = centile_data(fit, data; covariate = :x, n = 3, prob = [0.5])
    @test d.reference.flag === true
end

@testset "centile_data accepts data without the response column" begin
    x = collect(range(-1.0, 1.0; length = 20))
    flag = repeat([true, false], 10)
    data = (; y = x .+ flag .+ sin.(1:20), x, flag)
    fit = drm(bf(@formula(y ~ x + flag)), Gaussian(); data)
    @test centile_data(fit, (; x, flag); covariate = :x) == centile_data(fit, data; covariate = :x)
end
