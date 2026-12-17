using Test, DRModels, LinearAlgebra

# W12D-10-F2: with one row per structured level, the within-level sum of squares is
# exactly zero. Computing the level mean as (r·w)/w could miss r by an ulp, and the
# structured Gaussian likelihood then multiplied that error by w = exp(-2 log σ_e).
@testset "W12D-10-F2: one-row structured levels add no within-level term" begin
    w = exp(100.0)
    r = 1.75
    for _ in 1:20
        (r * w) / w != r && break
        r = nextfloat(r)
    end
    @test (r * w) / w != r                 # the fixture does exercise the rounding
    y = [r, -r]
    K = Matrix(1.0I, 2, 2)
    fit = DRModels._fit_structured_gaussian(DRModels.Gaussian(), y, ones(2, 1), ones(2, 1),
        [1, 2], 2, K, ["(Intercept)"], ["(Intercept)"], :g, 1e-8)
    θ = [0.0, -50.0, 0.0]                  # μ = 0, log σ_e = -50, log σ_s = 0
    # V = σ_e² I + I ≈ I, so nll = log(2π) + r² to rounding
    @test isapprox(fit.nll(θ), log(2π) + r^2; rtol = 1e-10)
end
