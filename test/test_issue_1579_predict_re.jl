using DRModels, Random, Test

@testset "#1579 predict re=:conditional on training data" begin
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

    pred0 = predict(fit, data)
    predc = predict(fit, data; re = :conditional)
    fc = fitted(fit)
    @test maximum(abs.(pred0 .- fitted(fit; re = :zero))) < 1e-10
    @test maximum(abs.(predc .- fc)) < 1e-10
    r = residuals(fit)
    @test maximum(abs.(r .- (data.y .- predc))) < 1e-10
end