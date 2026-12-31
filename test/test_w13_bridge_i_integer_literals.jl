using Test, DRModels

# W13D-11-F3: integer literals inside I() are R doubles. With Julia Int arithmetic
# 2^63 wrapped to -2^63 and flipped the sign of the design column.
@testset "W13D-11-F3: I() integer literals use double arithmetic" begin
    x = [1.0, 2, 3, 4]; y = [0.5, 1, 3, 2.5]
    o1 = drm_bridge(; formula = "y ~ I(x * (2^63/1e19))", family = "gaussian", data = (; y, x))
    z = x .* (2.0^63 / 1e19)
    o2 = drm_bridge(; formula = "y ~ z", family = "gaussian", data = (; y, z))
    k = only(filter(n -> startswith(n, "mu_I("), o1["coef_names"]))
    @test isapprox(o1["coef"][k], o2["coef"]["mu_z"]; rtol = 1e-6)
    @test o1["coef"][k] > 0
    # ordinary integer-literal arithmetic is unchanged
    o3 = drm_bridge(; formula = "y ~ I(x^2 + 1)", family = "gaussian", data = (; y, x))
    w = x .^ 2 .+ 1
    o4 = drm_bridge(; formula = "y ~ w", family = "gaussian", data = (; y, w))
    k3 = only(filter(n -> startswith(n, "mu_I("), o3["coef_names"]))
    @test isapprox(o3["coef"][k3], o4["coef"]["mu_w"]; rtol = 1e-8)
end
