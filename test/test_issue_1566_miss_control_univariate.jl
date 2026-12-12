using DRModels, Random, Test

@testset "univariate miss_control refusal names bivariate scope (#1566)" begin
    Random.seed!(26026)
    data = (
        y = [0.1, -0.3, NaN, 0.8, 0.2, -1.1, 0.4, 0.0, 0.6, -0.2],
        x = collect(range(-1.0, 1.0; length = 10)),
    )
    f = bf(@formula(y ~ 1 + x), @formula(sigma ~ 1))
  err = @test_throws ArgumentError drm(
        f,
        Gaussian();
        data = data,
        missing = miss_control(response = "fail"),
    )
    msg = sprint(showerror, err.value)
    @test occursin("miss_control", msg)
    @test occursin("bivariate", msg)
    @test !occursin("mi(x)", msg)
end