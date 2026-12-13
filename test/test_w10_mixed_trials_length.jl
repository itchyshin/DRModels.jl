using DRModels
using Test, Random

@testset "fit_mixed_family refuses trial vectors of the wrong length (W10D-05-F3)" begin
    rng = MersenneTwister(11)
    n = 6
    X = hcat(ones(n), randn(rng, n))
    y1 = Float64[1, 0, 2, 1, 3, 0]
    y2 = Float64[0, 1, 1, 0, 1, 1]
    @test_throws DimensionMismatch DRModels.fit_mixed_family(; y1 = y1, X1 = X, fam1 = DRModels.Poisson(),
        y2 = y2, X2 = X, fam2 = DRModels.Binomial(), trials2 = [1.0], confint = false)
    @test_throws DimensionMismatch DRModels.fit_mixed_family(; y1 = y2, X1 = X, fam1 = DRModels.Binomial(),
        y2 = y1, X2 = X, fam2 = DRModels.Poisson(), trials1 = ones(n + 1), confint = false)
    @test_throws DimensionMismatch DRModels.fit_mixed_family(; y1 = y2, X1 = X, fam1 = DRModels.Binomial(),
        y2 = y1, X2 = X, fam2 = DRModels.Poisson(), trials1 = [1.0, 1.0], confint = false)
    @test_throws DimensionMismatch DRModels.fit_mixed_family(; y1 = y1, X1 = X, fam1 = DRModels.Poisson(),
        y2 = y2, X2 = X, fam2 = DRModels.Binomial(), trials2 = ones(n + 2), confint = false)
end
