using Test, DRModels, Random

# W12D-06-F1: the sparse (selected-inverse) Laplace score of the K-component
# Poisson fitter read zᵢ' H⁻¹ zᵢ as if every loading were 1. With a random-slope
# loading the analytic gradient must still match the objective it differentiates.
@testset "W12D-06-F1: sparse Poisson Laplace gradient with a random-slope loading" begin
    rng = MersenneTwister(1214)
    n = 240; G1 = 24; G2 = 12
    g1 = repeat(1:G1, inner = n ÷ G1); g2 = repeat(1:G2, outer = n ÷ G2)
    x = randn(rng, n)
    b1 = 0.4 .* randn(rng, G1); b2 = 0.3 .* randn(rng, G2)
    λ = exp.(0.5 .+ x .* b1[g1] .+ b2[g2])
    y = Float64[rand(rng, DRModels.Distributions.Poisson(l)) for l in λ]
    X = ones(n, 1)
    comps = [(x, g1, G1, "g:x"), (ones(n), g2, G2, "h")]
    fit = DRModels._fit_poisson_crossed_laplace(DRModels.Poisson(), y, X, comps, ["(Intercept)"], 1e-6; se = false)
    θ = Vector{Float64}(fit.theta) .+ [0.05, -0.1, 0.08]
    g = zeros(3)
    fit.nllgrad(g, θ)
    h = 1e-5
    fd = [(fit.nll(θ .+ h .* (1:3 .== j)) - fit.nll(θ .- h .* (1:3 .== j))) / (2h) for j in 1:3]
    @test isapprox(g, fd; rtol = 1e-4, atol = 1e-5)
    # unit loadings (random intercepts only) keep their gradient
    comps1 = [(ones(n), g1, G1, "g"), (ones(n), g2, G2, "h"), (ones(n), repeat(1:6, outer = n ÷ 6), 6, "k")]
    fit1 = DRModels._fit_poisson_crossed_laplace(DRModels.Poisson(), y, X, comps1, ["(Intercept)"], 1e-6; se = false)
    θ1 = Vector{Float64}(fit1.theta) .+ [0.05, -0.1, 0.08, 0.02]
    g1v = zeros(4); fit1.nllgrad(g1v, θ1)
    fd1 = [(fit1.nll(θ1 .+ h .* (1:4 .== j)) - fit1.nll(θ1 .- h .* (1:4 .== j))) / (2h) for j in 1:4]
    @test isapprox(g1v, fd1; rtol = 1e-4, atol = 1e-5)
end
