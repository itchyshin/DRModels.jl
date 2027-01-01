# Issue #1845: Gaussian `(1 + x | g)` mean + `sigma ~ (1 | g)`, random-effect correlation near -1 or 1.
# The route built the inverse covariance from 1 / L22^2, so as log L22 fell towards -20 the Float64
# Laplace objective lost all precision: on the issue's data `drm()` reported logLik -18.207 where the
# same objective in 300-bit BigFloat is -22.197, and below log L22 = -20.9 it returned the 1e18
# failure value. The route now integrates over the whitened effect (identity prior, no inverse).
# Reference values come from an independent whitened implementation checked in 300-bit BigFloat:
# 22.19721749543 is the objective at the parameter values below for every log L22 from -9 to -40,
# and 22.197037572 is its minimum (BFGS, gradient 1.2e-7).
using DRModels, Test, Random, Logging

@testset "Gaussian (1 + x | g) + sigma (1 | g), correlation near the edge (#1845)" begin
    Random.seed!(2)
    G, m = 8, 6
    g = repeat(1:G, inner = m)
    x = randn(48)
    b0 = 0.25 .* randn(8)
    b1 = 0.15 .* randn(8)
    y = 0.3 .+ 0.4 .* x .+ b0[g] .+ b1[g] .* x .+ 0.35 .* randn(48)
    fit = with_logger(NullLogger()) do
        drm(bf(@formula(y ~ 1 + x + (1 + x | g)), @formula(sigma ~ 1 + (1 | g))),
            Gaussian(); data = (; y, x, g))
    end
    # the objective itself, at fixed parameter values with a tiny L22
    for b in (-19.977486, -20.9)
        θ = [0.1968942953757374, 0.3039313412901438, -1.0783752370223412, -2.0361677314539137, b,
             0.10718295601961365, -1.133164520201422]
        @test isapprox(fit.nll(θ), 22.19721749543; atol = 1e-8)
    end
    # the reported maximum
    @test isapprox(loglik(fit), -22.19704; atol = 1e-4)
end
