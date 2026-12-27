# test_i_term.jl -- native `I(...)` in `@formula` matches the R bridge design (#1625).
using DRModels, Test, Random, StatsModels, StatsAPI, LinearAlgebra

@testset "I(...) formula term (#1625)" begin
  @testset "design columns (closed form)" begin
    d = (; x = collect(1.0:6.0), z = collect(2.0:7.0), y = zeros(6))
    mu_rhs = bf(@formula(y ~ 1 + x + I(x^2) + I(x + z)), @formula(sigma ~ 1)).forms[1][2]
    sch = schema(mu_rhs, d)
    rhs = apply_schema(mu_rhs, sch, StatisticalModel)
    X = reduce(hcat, modelcols(rhs, d))
    @test String.(coefnames(rhs)) == ["(Intercept)", "x", "I(x^2)", "I(x + z)"]
    @test vec(X[:, 3]) ≈ d.x .^ 2
    @test vec(X[:, 4]) ≈ d.x .+ d.z
  end

  # Julia prints `2 * z` as `2z`; the coefficient name keeps the `*` that was written.
  @testset "names keep the operator after a number" begin
    d = (; x = collect(1.0:6.0), z = collect(2.0:7.0), y = zeros(6))
    rhs = bf(@formula(y ~ 1 + I(2 * z) + I(0.5 * x + 3 * z) + I((2 * x)^2) + I(-2 * z) +
                          I(2 * (x - 1))), @formula(sigma ~ 1)).forms[1][2]
    rhs = apply_schema(rhs, schema(rhs, d), StatisticalModel)
    @test String.(coefnames(rhs)) == ["(Intercept)", "I(2 * z)", "I(0.5 * x + 3 * z)", "I((2 * x)^2)", "I(-2 * z)",
                                      "I(2 * (x - 1))"]
    X = reduce(hcat, modelcols(rhs, d))
    @test X[:, 2] ≈ 2 .* d.z
    @test X[:, 3] ≈ 0.5 .* d.x .+ 3 .* d.z
    @test X[:, 4] ≈ (2 .* d.x) .^ 2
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

  @testset "native and bridge names agree" begin
    Random.seed!(1625)
    x = randn(40); z = randn(40)
    y = 0.5 .+ 0.3 .* x .+ 0.2 .* randn(40)
    f = bf(@formula(y ~ x + I(x + z) + I(2 * z) + I(x * z / 2) + I(x - z - 1)), @formula(sigma ~ 1))
    rhs = apply_schema(f.forms[1][2], schema(f.forms[1][2], (; y, x, z)), StatisticalModel)
    native = String.(coefnames(rhs))
    @test native == ["x", "I(x + z)", "I(2 * z)", "I(x * z/2)", "I(x - z - 1)"]
    for term in native[2:end]
      bridge = drm_bridge(formula = "y ~ x + $term; sigma ~ 1", family = "gaussian",
                          data = Dict("y" => y, "x" => x, "z" => z))
      @test any(n -> occursin(term, String(n)), bridge["coef_names"])
    end
  end

  @testset "refusals (safe grammar)" begin
    d = (; x = collect(1.0:4.0), y = zeros(4))
    @test_throws ArgumentError drm(bf(@formula(y ~ I(log(x))), @formula(sigma ~ 1)), Gaussian(); data = d,
                                   control = DRMControl(se = false))
  end

  @testset "a column typed `Union{Missing,Float64}`; prediction" begin
    x = collect(-2.0:0.25:2.0)
    y = 0.3 .+ 0.4 .* x .+ 0.2 .* x .^ 2 .+ 0.1 .* sin.(7 .* x)
    f = bf(@formula(y ~ x + I(x^2)), @formula(sigma ~ 1))
    fit = drm(f, Gaussian(); data = (; y, x))
    byhand = drm(bf(@formula(y ~ x + x2), @formula(sigma ~ 1)), Gaussian(); data = (; y, x, x2 = x .^ 2))
    @test loglik(fit) ≈ loglik(byhand) rtol = 1e-10
    # no value is missing, so the column type alone is not a reason to refuse
    typed = drm(f, Gaussian(); data = (; y, x = Vector{Union{Missing,Float64}}(x)))
    @test coef(typed) ≈ coef(fit) rtol = 1e-10
    full = Union{Missing,Float64}[1.0, 2.0]
    @test DRModels._i_collect(DRModels.Term(:x), (; x = full)) == [1.0, 2.0]
    b = coef(fit, :mu)
    @test predict(fit, (; x = [0.5, 3.0])) ≈ [b[1] + b[2] * v + b[3] * v^2 for v in (0.5, 3.0)]
    col = Union{Missing,Float64}[1.0, missing]
    @test_throws "contains `missing`" DRModels._i_collect(DRModels.Term(:x), (; x = col))
    @test_throws "must be numeric" DRModels._i_collect(DRModels.Term(:x), (; x = ["a", "b"]))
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

  # A predictor formula in `impute = (x = @formula(...),)` never passes through `bf`. Its
  # `I(...)` used to stay `LinearAlgebra.I` and the fit stopped with a `MethodError`
  # (`nameof(::UniformScaling)`, or `I(::Float64)` when the columns were built).
  @testset "`I(...)` in an `impute` predictor formula (not built by `bf`)" begin
    n = 32
    z = collect(range(-1.2, 1.2; length = n))
    xfull = 0.15 .+ 0.65 .* z .+ 0.2 .* z .^ 2 .+ 0.15 .* sin.(1:n)
    y = 0.3 .+ 0.4 .* z .+ 0.7 .* xfull .+ 0.18 .* cos.(1:n)
    x = Union{Missing,Float64}[i in (8, 18, 24) ? missing : xfull[i] for i in 1:n]
    d = (; y, x, z, z2 = z .^ 2)
    form = bf(@formula(y ~ z + mi(x)), @formula(sigma ~ 1))
    ctl = miss_control(response = "include", predictor = "model")
    jfit(imp) = drm(form, Gaussian(); data = d, impute = imp, missing = ctl, g_tol = 1e-8)
    ref = jfit((x = @formula(x ~ z + z2),))            # the same design, squared column by hand
    for imp in ((x = @formula(x ~ z + I(z^2)),),
                (x = impute_model(@formula(x ~ z + I(z^2))),),
                (x = DRModels.JointImputeModel(@formula(x ~ z + I(z^2)), Gaussian()),))
      fit = jfit(imp)
      @test coef(fit, :mi_x) ≈ coef(ref, :mi_x) rtol = 1e-10
      @test coef(fit, :mu) ≈ coef(ref, :mu) rtol = 1e-10
      @test loglik(fit) ≈ loglik(ref) rtol = 1e-12
    end
    # The stored predictor formula builds the squared column; one without `I(...)` is kept as given.
    f = impute_model(@formula(x ~ z + I(z^2))).formula
    rhs = apply_schema(f.rhs, schema(f.rhs, d), StatisticalModel)
    @test String.(coefnames(rhs))[end] == "I(z^2)"
    @test vec(reduce(hcat, modelcols(rhs, d))[:, end]) ≈ z .^ 2
    g = @formula(x ~ z + log(z2))
    @test impute_model(g).formula === g
  end
end
