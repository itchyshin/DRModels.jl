# Refs #2017: the missing-predictor fitter is logit only, so other links are refused.
using DRModels
using Test

@testset "impute_model Binomial link (#2017)" begin
    for link in (:probit, :cloglog)
        @test_throws "logit link only" impute_model(@formula(x ~ z); family = DRModels.Binomial(link))
    end
    spec = impute_model(@formula(x ~ z); family = DRModels.Binomial(:logit))
    @test spec.family.link === :logit
end
