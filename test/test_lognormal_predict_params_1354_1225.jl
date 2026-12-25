using Test, DRModels, StatsModels

@testset "Issue #1354: LogNormal predict_parameters(:mu) parity with predict and drmTMB" begin
    x = [sin(i) for i in 1:80]
    y = [exp(0.3 + 0.5 * x[i] + 0.4 * cos(7 * i)) for i in 1:80]
    data = (; y, x)
    fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), LogNormal(); data)
    nd = (; x = [0.0, 1.0])

    p_resp = predict(fit, nd; type = :response)
    p_link = predict(fit, nd; type = :link)
    pp_resp = predict_parameters(fit, nd; type = :response)
    pp_link = predict_parameters(fit, nd; type = :link)

    @test pp_resp[:mu] ≈ p_resp atol = 1e-12
    @test pp_resp[:mu] ≈ p_link atol = 1e-12
    @test pp_link[:mu] ≈ p_link atol = 1e-12
    @test pp_resp[:mu] ≈ [0.3038357, 0.8321319] atol = 1e-4

    # SEs on :response and :link match (identity link for log-scale mu)
    pp_resp_se = predict_parameters(fit, nd; type = :response, se = true)
    pp_link_se = predict_parameters(fit, nd; type = :link, se = true)
    @test pp_resp_se[:mu].value ≈ pp_link_se[:mu].value atol = 1e-12
    @test pp_resp_se[:mu].se ≈ pp_link_se[:mu].se atol = 1e-12
    @test all(isfinite, pp_resp_se[:mu].se)
    @test all(>(0.0), pp_resp_se[:mu].se)

    # In-sample predict_parameters(fit) also returns log-scale mu
    pp_insample = predict_parameters(fit; type = :response)
    @test pp_insample[:mu] ≈ predict(fit; type = :response) atol = 1e-12

    # type = :mean and type = :median remain E[Y] and exp(mu)
    σ = pp_resp[:sigma]
    @test predict(fit, nd; type = :median) ≈ exp.(pp_resp[:mu]) atol = 1e-12
    @test predict(fit, nd; type = :mean) ≈ exp.(pp_resp[:mu] .+ σ .^ 2 ./ 2) atol = 1e-12
end
