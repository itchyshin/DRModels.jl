using Test, DRModels, Random, Statistics

# W10D-05-F6: the mixed-family bootstrap samplers use the same η and σ clamps
# as the fitted likelihood (_mf_obs_ll), so the draws follow the fitted law.
@testset "W10D-05-F6: mixed-family bootstrap samplers match the likelihood clamps" begin
    rng = MersenneTwister(20261214)
    n = 4000
    # log mean 25 is inside the likelihood's ±30 clamp: draws must centre on exp(25)
    g = [DRModels._mf_rand(DRModels.Gamma(), 25.0, 1, 0.5, rng) for _ in 1:n]
    @test isapprox(mean(g) / exp(25.0), 1.0; atol = 0.05)
    nb = [DRModels._mf_rand(DRModels.NegBinomial2(), 25.0, 1, 0.5, rng) for _ in 1:n]
    @test isapprox(mean(nb) / exp(25.0), 1.0; atol = 0.05)
    # log mean 40 is scored at the clamp 30, so the draws centre on exp(30)
    g40 = [DRModels._mf_rand(DRModels.Gamma(), 40.0, 1, 0.5, rng) for _ in 1:n]
    @test isapprox(mean(g40) / exp(30.0), 1.0; atol = 0.05)
    nb40 = [DRModels._mf_rand(DRModels.NegBinomial2(), 40.0, 1, 0.5, rng) for _ in 1:n]
    @test isapprox(mean(nb40) / exp(30.0), 1.0; atol = 0.05)
    # σ below the likelihood floor 3.1e-7 is scored as 3.1e-7: the Gamma CV is 3.1e-7
    g2 = [DRModels._mf_rand(DRModels.Gamma(), 0.0, 1, 1e-9, rng) for _ in 1:n]
    @test isapprox(std(g2) / mean(g2), 3.1e-7; rtol = 0.1)
    # Beta: precision φ = 1/3.1e-7^2 at μ = 0.5, so sd = sqrt(0.25 / (φ + 1))
    b = [DRModels._mf_rand(DRModels.Beta(), 0.0, 1, 1e-9, rng) for _ in 1:n]
    @test isapprox(std(b), sqrt(0.25 / (inv(3.1e-7^2) + 1)); rtol = 0.1)
    # a huge NB2 mixing rate (μ = e^30, σ = 1500) draws finite counts, no Int overflow
    big = [DRModels._mf_rand(DRModels.NegBinomial2(), 30.0, 1, 1500.0, rng) for _ in 1:2000]
    @test all(x -> isfinite(x) && x >= 0 && x == round(x), big)
    # ordinary Gamma arguments are inside both clamps: the draws are unchanged
    r1 = MersenneTwister(7); r2 = MersenneTwister(7)
    @test DRModels._mf_rand(DRModels.Gamma(), 1.0, 1, 0.4, r1) ==
          rand(r2, DRModels.Distributions.Gamma(inv(0.4^2), exp(1.0) * 0.4^2))
    # ordinary NB2 draws keep the NB2 mean and variance μ + μ²θ⁻¹
    nb0 = [DRModels._mf_rand(DRModels.NegBinomial2(), log(5.0), 1, 0.5, rng) for _ in 1:20000]
    @test isapprox(mean(nb0), 5.0; rtol = 0.05)
    @test isapprox(var(nb0), 5.0 + 25.0 * 0.25; rtol = 0.1)
end
