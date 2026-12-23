# refs #1591 — LogNormal predict with scalar covariate columns
using DRModels, Random, Test

@testset "issue 1591: LogNormal predict scalar newdata" begin
    Random.seed!(31)
    n = 40
    x = rand(n)
    y = exp.(0.2 .+ 0.5 .* x .+ 0.1 .* randn(n))
    fit = drm(bf(@formula(y ~ x)), LogNormal(); data = (; y, x))
    pred_vec = predict(fit, (; x = [0.5]); type = :median)
    pred_scl = predict(fit, (; x = 0.5); type = :median)
    @test length(pred_scl) == 1
    @test isapprox(pred_scl[1], pred_vec[1]; rtol = 1e-10)
    link_vec = predict(fit, (; x = [0.5]); type = :link)
    link_scl = predict(fit, (; x = 0.5); type = :link)
    @test isapprox(link_scl[1], link_vec[1]; rtol = 1e-10)
end
