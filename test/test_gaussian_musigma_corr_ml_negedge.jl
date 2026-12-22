# Issue #1366, negative side: Gaussian `(1 | p | g)` in mu and sigma, ML, true correlation near -1.
# The near-+1 fixture test covers one sign; the inner-mode failure is symmetric in the sign of rho, so
# this simulated data set (40 groups of 5 rows, true rho = -0.999, StableRNG seed 1003) pins the other
# edge. Before the whitened-coordinate evaluation the fit returned logLik -1e18 / converged = false on
# several processor kernels. The reference logLik -248.7337 is the value every route that did converge
# reached (to four decimals), because the likelihood is flat in atanh(rho) towards -1.
using DRModels, Test, StableRNGs, Logging

@testset "Gaussian (1|p|g) mu+sigma ML, correlation near -1 (#1366)" begin
    rng = StableRNG(1003)
    G, k, ρ = 40, 5, -0.999
    sa, sb = exp(-0.5249), exp(-1.5076)
    g = String[]; x1 = Float64[]; x2 = Float64[]; y = Float64[]
    for j in 1:G
        z1, z2 = randn(rng), randn(rng)
        a = sa * z1; b = sb * (ρ * z1 + sqrt(1 - ρ^2) * z2)
        for _ in 1:k
            u1 = randn(rng); u2 = randn(rng)
            mu = 0.5725 + 0.4546 * u1 - 0.3349 * u2 + a
            sg = exp(-0.2487 + 0.385 * u1 + b)
            push!(g, "g" * lpad(string(j), 3, '0')); push!(x1, u1); push!(x2, u2); push!(y, mu + sg * randn(rng))
        end
    end
    d = (; y, x1, x2, g)
    f = bf(@formula(y ~ x1 + x2 + (1 | p | g)), @formula(sigma ~ 1 + x1 + (1 | p | g)))
    fit = with_logger(NullLogger()) do
        drm(f, Gaussian(); data = d)
    end
    @test fit.loglik > -1e17                       # not the failed-objective sentinel
    @test fit.converged
    @test isapprox(fit.loglik, -248.7337; atol = 5e-3)
    @test fit.theta[end] < -6                      # correlation at the negative edge (atanh scale)
end
