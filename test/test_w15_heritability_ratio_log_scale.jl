using Test, DRModels, ForwardDiff

# W15D-01-F5: the variance-ratio kernel exponentiated absolute log variances before dividing,
# so equal huge variances gave Inf/Inf and equal tiny ones 0/0. The ratio is 0.5 either way.
@testset "W15D-01-F5: variance ratio is computed on the log scale" begin
    g = DRModels._ratio_closure(1, [1, 2])
    @test g([354.6, 354.6]) ≈ 0.5
    @test g([-400.0, -400.0]) ≈ 0.5
    @test g([1000.0, -1000.0]) ≈ 1.0
    # ordinary values and derivatives are unchanged
    θ = [log(2.0), log(3.0)]
    @test g(θ) ≈ 4 / (4 + 9)
    r = 4 / 13
    @test ForwardDiff.gradient(g, θ) ≈ [2r * (1 - r), -2r * (1 - r)]
    # residual with random-intercept scale: E[sigma^2] = exp(2 b0 + 2 sum omega^2)
    gr = DRModels._ratio_closure(1, [1, 2]; resid = 2, omega = [3])
    θr = [0.2, 0.1, -0.3]
    v1 = exp(2 * 0.2); v2 = exp(2 * 0.1 + 2 * exp(2 * -0.3))
    @test gr(θr) ≈ v1 / (v1 + v2)
    # an infinite residual log variance keeps the plain ratio (0), not NaN
    @test gr([0.0, 0.0, 355.0]) == 0.0
end
