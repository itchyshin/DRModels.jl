# The bridge's `fitted`/`residuals` for zero-truncated counts without a hurdle
# part (#1791): drmTMB ships E[Y | Y > 0] = mu / (1 - P(0)) and y minus that,
# while `dpars["mu"]` stays the untruncated component mean.
using DRModels
using Test

const _TRM_X = repeat([-1.0, 0.0, 1.0], 40)
# Positive counts whose mean rises with x, overdispersed relative to Poisson.
const _TRM_Y = Float64[(1, 2, 1, 3, 1, 1, 6, 2)[mod1(i, 8)] + (_TRM_X[i] > 0 ? mod(i, 5) : 0)
                       for i in 1:120]
const _TRM_DATA = (; y = _TRM_Y, x = _TRM_X)

@testset "bridge fitted/residuals for zero-truncated counts (#1791)" begin
    @testset "truncated NB2" begin
        out = drm_bridge(; formula = Dict("mu" => "y ~ x", "sigma" => "sigma ~ 1"),
                         family = "truncated_nbinom2", data = _TRM_DATA)
        fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), TruncatedNegBinomial2();
                  data = _TRM_DATA)
        mu = out["dpars"]["mu"]; size = out["dpars"]["sigma"] .^ -2
        ey = mu ./ (1 .- (size ./ (size .+ mu)) .^ size)
        @test out["fitted"] ≈ ey rtol = 1e-8
        @test out["residuals"] ≈ _TRM_Y .- ey atol = 1e-7
        @test minimum(out["fitted"] .- mu) > 0.05          # a real change
        @test out["fitted"] ≈ fitted(fit) rtol = 1e-8       # native E[Y]
        @test mu ≈ fit.means[:mu] rtol = 1e-8               # dpar stays the component mean
    end

    @testset "truncated Poisson" begin
        out = drm_bridge(; formula = Dict("mu" => "y ~ x"),
                         family = "truncated_poisson", data = _TRM_DATA)
        mu = out["dpars"]["mu"]
        ey = mu ./ (1 .- exp.(-mu))
        @test out["fitted"] ≈ ey rtol = 1e-10
        @test out["residuals"] ≈ _TRM_Y .- ey atol = 1e-9
        @test minimum(out["fitted"] .- mu) > 0.05
        # The Poisson score equation: the truncated means average to mean(y).
        @test sum(out["fitted"]) ≈ sum(_TRM_Y) rtol = 1e-6
    end
end
