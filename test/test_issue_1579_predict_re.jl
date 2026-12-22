# refs #1579: for a Gaussian location-scale fit with random intercepts on `mu` and `sigma`,
# `predict(fit)` is the conditional prediction, so it agrees with `fitted` and `residuals`;
# `predict(fit, data)` is the population-level one.
module TestIssue1579PredictRe

using DRModels, Random, Test

@testset "#1579 predict(fit) agrees with residuals (random intercepts on mu and sigma)" begin
    Random.seed!(2)
    G = 12
    m = 5
    n = G * m
    g = repeat(1:G, inner = m)
    x = randn(n)
    bμ = randn(G) .* 0.5
    bσ = randn(G) .* 0.3
    y = [0.8 + 0.5 * x[i] + bμ[g[i]] +
         exp(0.1 + 0.15 * x[i] + bσ[g[i]]) * randn() for i in 1:n]
    data = (; y, x, g)

    fit = drm(
        bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1 + (1 | g))),
        Gaussian(); data = data)

    @test predict(fit) == fitted(fit)
    @test residuals(fit) == y .- predict(fit)
    @test predict(fit, data) ≈ fitted(fit; re = :zero) atol = 1e-10
    @test maximum(abs.(predict(fit) .- predict(fit, data))) > 0.05   # the group effects are in
end

end
