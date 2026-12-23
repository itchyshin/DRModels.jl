using Test
using DRModels
using Random

@testset "#1354 LogNormal predict_parameters identity link" begin
    x = [sin(i) for i in 1:80]
    nd = (; x = [-1.0, -0.5, 0.0, 0.5, 1.0])

    @testset "Univariate location and standard errors" begin
        y = [exp(0.3 + 0.5x[i] + 0.4cos(7i)) for i in 1:80]
        spec = bf(@formula(y ~ x), @formula(sigma ~ 1))
        fit = drm(spec, LogNormal(); data = (; x, y))

        resp = predict_parameters(fit, nd; type = :response)
        link = predict_parameters(fit, nd; type = :link)
        @test resp[:mu] ≈ predict(fit, nd; type = :response)
        @test resp[:mu] ≈ link[:mu]

        pp_resp = predict_parameters(fit, nd; type = :response, se = true)
        pp_link = predict_parameters(fit, nd; type = :link, se = true)
        @test pp_resp[:mu].value ≈ resp[:mu]
        @test pp_resp[:mu].se ≈ pp_link[:mu].se
        @test pp_resp[:sigma].value ≈ exp.(pp_link[:sigma].value)
        @test pp_resp[:sigma].se ≈ pp_resp[:sigma].value .* pp_link[:sigma].se
    end

    @testset "Bivariate locations" begin
        rng = Random.Xoshiro(1354)
        z1 = randn(rng, length(x))
        z2 = randn(rng, length(x))
        y1 = exp.(0.3 .+ 0.5 .* x .+ 0.4 .* z1)
        y2 = exp.(-0.2 .- 0.3 .* x .+ 0.2 .* z1 .+ 0.5 .* z2)
        spec = bf(
            mu1 = @formula(y1 ~ x),
            mu2 = @formula(y2 ~ x),
            sigma1 = @formula(sigma1 ~ 1),
            sigma2 = @formula(sigma2 ~ 1),
            rho12 = @formula(rho12 ~ 1),
        )
        bfit = drm(spec, LogNormal(); data = (; x, y1, y2))

        resp = predict_parameters(bfit, nd; type = :response)
        link = predict_parameters(bfit, nd; type = :link)
        @test resp[:mu1] ≈ link[:mu1]
        @test resp[:mu2] ≈ link[:mu2]
    end
end
