# test/test_q4_gtol_default.jl
# drm()'s default q4_g_tol is 1e-4 for the four-axis (q=4) phylogenetic location-scale
# model. At the former default, 1e-3, ML fits stopped up to 0.35 log-likelihood units
# short of the optimum. The data below are fixed numbers, so every Julia version fits
# the same table.
module TestQ4GtolDefault
using DRModels, Test, Random

const PHY = DRModels.random_balanced_tree(16; branch_length = 0.2)
const SP = repeat(String.(PHY.leaf_names), inner = 3)
const X = [sin(1.7i) for i in 1:48]
const Z1 = [cos(2.3i) + 0.6 * sin(0.31i^2) for i in 1:48]
const Z2 = [sin(0.9i + 1) + 0.6 * cos(0.47i^2) for i in 1:48]
const A = repeat([0.7 * sin(0.8k) for k in 1:16], inner = 3)
const B = repeat([0.4 * cos(0.5k) for k in 1:16], inner = 3)
const Y1 = 0.5 .+ 0.5 .* X .+ A .+ exp.(-0.5 .+ B) .* Z1
const Y2 = -0.2 .+ 0.3 .* X .+ 0.6 .* A .+ exp.(-0.5 .- B) .* Z2
const F = bf(mu1 = @formula(y1 ~ x + phylo(1 | p | species)),
             mu2 = @formula(y2 ~ x + phylo(1 | p | species)),
             sigma1 = @formula(sigma1 ~ 1 + phylo(1 | p | species)),
             sigma2 = @formula(sigma2 ~ 1 + phylo(1 | p | species)),
             rho12 = @formula(rho12 ~ 1))
const DAT = (; y1 = Y1, y2 = Y2, x = X, species = SP)
const LDAT = (; y1 = exp.(Y1), y2 = exp.(Y2), x = X, species = SP)

@testset "default q4_g_tol is 1e-4" begin
    for (fam, dat) in ((Gaussian(), DAT), (LogNormal(), LDAT))
        fit(; kw...) = drm(F, fam; data = dat, tree = PHY, q4_vcov = false, kw...)
        d, loose = fit(), fit(q4_g_tol = 1e-3)
        @test d.theta == fit(q4_g_tol = 1e-4).theta
        @test d.theta != loose.theta                    # the data can tell the two apart
        @test loglik(d) >= loglik(loose)
    end
    reml(; kw...) = drm(F, Gaussian(); data = DAT, tree = PHY, method = :REML, q4_vcov = false, kw...)
    @test reml().theta == reml(q4_g_tol = 1e-4).theta
    @test reml().theta != reml(q4_g_tol = 1e-3).theta
end

@testset "bootstrap_sigma_a refits at q4_g_tol = 1e-4 by default" begin
    fit = drm(F, Gaussian(); data = DAT, tree = PHY, q4_vcov = false)
    draws(; kw...) = bootstrap_sigma_a(fit; data = DAT, B = 3, rng = MersenneTwister(1),
                                       check_converged = false, kw...).draws
    @test draws() == draws(q4_g_tol = 1e-4)
    @test draws() != draws(q4_g_tol = 1e-3)
end
end # module
