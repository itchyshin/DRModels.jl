# test_i_term.jl -- native `I(...)` in `@formula` matches the R bridge design (#1625).
using DRModels, Test, Random, StatsModels, StatsAPI, LinearAlgebra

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

  @testset "`I` is LinearAlgebra.I: no export clash, identity operator intact" begin
    @test DRModels.I === LinearAlgebra.I
    # A session that loads both packages must still resolve `I` (two different
    # exported bindings would leave it undefined).
    both = Module()
    Core.eval(both, :(using DRModels, LinearAlgebra))
    @test Core.eval(both, :I) === LinearAlgebra.I
    @test Core.eval(both, :(Matrix{Float64}(I, 2, 2))) == [1.0 0.0; 0.0 1.0]
    @test Core.eval(both, :(2.0 * I)) === LinearAlgebra.UniformScaling(2.0)
    # `using DRModels` alone is enough for `I(...)` in a formula.
    only_drm = Module()
    Core.eval(only_drm, :(using DRModels))
    f = Core.eval(only_drm, :(bf(@formula(y ~ x + I(x^2)), @formula(sigma ~ 1))))
    d = (; x = collect(1.0:4.0), y = zeros(4))
    rhs = f.forms[1][2]
    rhs = apply_schema(rhs, schema(rhs, d), StatisticalModel)
    @test String.(coefnames(rhs))[end] == "I(x^2)"
    @test vec(reduce(hcat, modelcols(rhs, d))[:, end]) ≈ d.x .^ 2
  end

  @testset "`I(...)` nested in other terms and in other formulas" begin
    d = (; x = collect(1.0:6.0), z = collect(2.0:7.0), y = zeros(6))
    f = bf(@formula(y ~ x & I(z^2)), @formula(sigma ~ I(x / 2)))
    mu = apply_schema(f.forms[1][2], schema(f.forms[1][2], d), StatisticalModel)
    @test vec(modelcols(mu, d)) ≈ d.x .* d.z .^ 2
    sg = last(only(filter(p -> first(p) === :sigma, f.forms)))
    sg = apply_schema(sg, schema(sg, d), StatisticalModel)
    @test vec(modelcols(sg, d)) ≈ d.x ./ 2
    # A formula with no `I(...)` is stored untouched.
    g = @formula(y ~ x + log(z))
    @test bf(g, @formula(sigma ~ 1)).forms[1][2] === g.rhs
  end
end
