using Test, DRModels

# W14D-05-F2: predict_parameters(...; type = :response, se = true) multiplied the link-scale
# SE by the logistic derivative for every Binomial link. For an intercept-only fit the
# response SE of p-hat must equal the binomial SE sqrt(p(1-p)/n) whatever the link.
@testset "W14D-05-F2: Binomial response SE uses the fitted link's derivative" begin
    for (n1, n0) in ((40, 40), (30, 10)), lk in (:logit, :probit, :cloglog)
        y = [fill(0.0, n0); fill(1.0, n1)]; x = zeros(length(y))
        fit = drm(bf(@formula(y ~ 1)), Binomial(link = lk); data = (; y, x))
        out = predict_parameters(fit, (; x = [0.0]); type = :response, se = true)[:mu]
        p = n1 / (n0 + n1)
        @test isapprox(out.value[1], p; atol = 1e-6)
        @test isapprox(out.se[1], sqrt(p * (1 - p) / (n0 + n1)); rtol = 1e-3)
    end
end
