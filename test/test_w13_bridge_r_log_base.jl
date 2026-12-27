using Test, DRModels

# W13D-11-F1: R's log(x, base) is log_base(x). The bridge passed the arguments to
# Julia's log(base, x) in R's order, so the column was the reciprocal log_x(base).
@testset "W13D-11-F1: bridge translates R's two-argument log" begin
    x = [2.0, 4, 8, 16, 32, 64]; y = [1.0, 3, 2, 6, 4, 7]
    o1 = drm_bridge(; formula = "y ~ log(x, 2)", family = "gaussian", data = (; y, x))
    o2 = drm_bridge(; formula = "y ~ lx", family = "gaussian", data = (; y, lx = log2.(x)))
    @test "mu_log(x, 2)" in o1["coef_names"]            # the public label stays R's spelling
    @test isapprox(o1["coef"]["mu_log(x, 2)"], o2["coef"]["mu_lx"]; rtol = 1e-6)
    @test isapprox(o1["coef"]["mu_(Intercept)"], o2["coef"]["mu_(Intercept)"]; atol = 1e-6)
    # one-argument log is untouched (natural log)
    o3 = drm_bridge(; formula = "y ~ log(x)", family = "gaussian", data = (; y, x))
    o4 = drm_bridge(; formula = "y ~ lx", family = "gaussian", data = (; y, lx = log.(x)))
    @test isapprox(o3["coef"]["mu_log(x)"], o4["coef"]["mu_lx"]; rtol = 1e-6)
end
