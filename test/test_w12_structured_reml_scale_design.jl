using Test, DRModels, Random, LinearAlgebra

# W12D-10-F1: the dense structured Gaussian REML restriction used exp(βσ) on every
# row when the scale design has one column, which is only right for an intercept.
function _w12_dense_reml_nll(y, Xμ, Xσ, gidx, G, K, θ)
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    βμ = θ[1:pμ]; βσ = θ[pμ+1:pμ+pσ]; σs = exp(θ[pμ+pσ+1])
    n = length(y)
    Z = zeros(n, G); for i in 1:n; Z[i, gidx[i]] = 1.0; end
    V = Diagonal(exp.(2 .* (Xσ * βσ))) + σs^2 .* (Z * K * Z')
    r = y .- Xμ * βμ
    cV = cholesky(Symmetric(Matrix(V)))
    ml = 0.5 * (logdet(cV) + dot(r, cV \ r)) + 0.5 * n * log(2π)
    return ml + 0.5 * logdet(Symmetric(Xμ' * (cV \ Xμ))) - 0.5 * pμ * log(2π)
end

@testset "W12D-10-F1: structured Gaussian REML with sigma ~ 0 + x" begin
    rng = MersenneTwister(20261214)
    G = 15; n = 60
    gidx = repeat(1:G, inner = 4)
    A = randn(rng, G, G); K = A * A' ./ G + I
    x = 0.5 .+ rand(rng, n)
    Xμ = hcat(ones(n), randn(rng, n))
    u = 0.7 .* (cholesky(Symmetric(K)).L * randn(rng, G))
    y = Xμ * [1.0, 0.5] .+ u[gidx] .+ exp.(0.4 .* x) .* randn(rng, n)
    for Xσ in (reshape(x, n, 1), ones(n, 1))
        fit = DRModels._fit_structured_gaussian(DRModels.Gaussian(), y, Xμ, Xσ, gidx, G, K,
            ["(Intercept)", "z"], ["x"], :g, 1e-8; reml = true)
        θ = Vector{Float64}(fit.theta)
        @test isapprox(-fit.reml_loglik, _w12_dense_reml_nll(y, Xμ, Xσ, gidx, G, K, θ); rtol = 1e-8)
    end
end
