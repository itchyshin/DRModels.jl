# test_i_term.jl -- native `I(...)` in `@formula` matches the R bridge design (#1625).
using DRModels, Test, Random, StatsModels, StatsAPI

@testset "I(...) formula term (#1625)" begin
  @testset "design columns (closed form)" begin
    d = (; x = collect(1.0:6.0), z = collect(2.0:7.0), y = zeros(6))
    mu_rhs = bf(@formula(y ~ 1 + x + I(x^2) + I(x + z)), @formula(sigma ~ 1)).forms[1][2]
    sch = schema(mu_rhs, d)
    rhs = apply_schema(mu_rhs, sch, StatisticalModel)
    X = reduce(hcat, modelcols(rhs, d))
    @test String.(coefnames(rhs)) == ["(Intercept)", "x", "I(x^2)", "I(x+z)"]
    @test vec(X[:, 3]) ≈ d.x .^ 2
    @test vec(X[:, 4]) ≈ d.x .+ d.z
  end

  @testset "Gaussian fit + drmTMB bridge parity (coefficient names)" begin
    Random.seed!(20261128)
    n = 50
    x = randn(n)
    y = 0.9 .+ 0.4 .* x .+ 0.2 .* x .^ 2 .+ 0.15 .* randn(n)
    d = (; y, x)
    fit = drm(bf(@formula(y ~ x + I(x^2)), @formula(sigma ~ 1)), Gaussian();
              data = d, control = DRMControl(se = false, seed = 3))
    @test haskey(Dict(fit.coefnames...), :mu)
    mu_names = Dict(fit.coefnames...)[:mu]
    @test mu_names == ["(Intercept)", "x", "I(x^2)"]
    @test isfinite(loglik(fit))
    bridge = drm_bridge(formula = "y ~ x + I(x^2); sigma ~ 1", family = "gaussian",
                        data = Dict("y" => collect(y), "x" => collect(x)))
    @test any(n -> occursin("I(x^2)", String(n)), bridge["coef_names"])
  end

  @testset "refusals (safe grammar)" begin
    d = (; x = collect(1.0:4.0), y = zeros(4))
    @test_throws ArgumentError drm(bf(@formula(y ~ I(log(x))), @formula(sigma ~ 1)), Gaussian(); data = d,
                                   control = DRMControl(se = false))
  end
end