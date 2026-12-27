using DRModels
using Test

# #1766: the cross-family profile interval holds rho at the trial value. With the
# earlier fixed 1e4 penalty the solve stopped short of it on a sharp likelihood, and
# the interval came out several times too wide.
@testset "mixed-family profile CI holds rho fixed (#1766)" begin
    q = 3.841458820694124   # chi-square(1) 0.95 quantile

    @testset "issue example: exact bounds +-0.0062, was +-0.0376" begin
        lo, hi = DRModels._mf_profile_ci(t -> 5e4 * t[1]^2, t -> tanh(t[1]), [0.0], 0.0, 0.95)
        exact = tanh(sqrt(q / 1e5))
        @test hi ≈ exact rtol = 0.02
        @test lo ≈ -exact rtol = 0.02
    end

    @testset "sharp likelihood with a correlated nuisance parameter" begin
        # Minimising over s[2] leaves 5e4 * 3/4 * s[1]^2 for s = t - t-hat.
        t̂ = [0.4, -0.3]
        nll(t) = 5e4 * ((t[1] - t̂[1])^2 + (t[1] - t̂[1]) * (t[2] - t̂[2]) + (t[2] - t̂[2])^2)
        lo, hi = DRModels._mf_profile_ci(nll, t -> tanh(t[1]), t̂, tanh(t̂[1]), 0.95)
        half = sqrt(q / 7.5e4)
        ρ̂ = tanh(t̂[1])
        @test hi - ρ̂ ≈ tanh(t̂[1] + half) - ρ̂ rtol = 0.02
        @test ρ̂ - lo ≈ ρ̂ - tanh(t̂[1] - half) rtol = 0.02
    end
end
