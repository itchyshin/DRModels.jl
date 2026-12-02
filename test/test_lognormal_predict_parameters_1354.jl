# #1354 / #1423 option B: LogNormal `predict_parameters(type=:response)[:mu]` stays exp(η).
using DRModels
using Test

@testset "LogNormal predict_parameters response mu (#1354 option B)" begin
    x = [sin(i) for i in 1:80]
    y = [exp(0.3 + 0.5 * x[i] + 0.4 * cos(7 * i)) for i in 1:80]
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), LogNormal(); data = (; y, x))
    nd = (; x = [0.0, 1.0])
    μ_log = predict(fit, nd; type = :response)
    mu_pp = predict_parameters(fit, nd; type = :response)[:mu]
    @test mu_pp ≈ exp.(μ_log) atol = 1e-10
    @test mu_pp ≈ predict_parameters(fit, nd; type = :link)[:mu] |> x -> exp.(x) atol = 1e-10
    @test !(mu_pp ≈ μ_log)
    @test all(mu_pp .> 1.0)
end