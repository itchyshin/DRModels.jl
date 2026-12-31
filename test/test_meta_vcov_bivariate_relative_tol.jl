# meta_vcov_bivariate: the per-study PSD check is scale-relative (CCE-18 D20-F2).
# An absolute 1e-12 slack used to accept indefinite 2x2 sampling blocks whenever
# the variances were small; drmTMB (R/meta-vcov.R) rejects them on any scale.
using DRModels, Test, LinearAlgebra

@testset "meta_vcov_bivariate: scale-relative PSD check" begin
    # The audit's counterexample: indefinite (eigenvalues ~ 5.1e-7, -4.9e-7).
    @test eigmin([1e-8 5e-7; 5e-7 1e-8]) < 0
    @test_throws ArgumentError meta_vcov_bivariate([1e-8], [1e-8]; cov12 = 5e-7)
    @test_throws ArgumentError meta_vcov_bivariate([1e-8, 0.02], [1e-8, 0.03]; cov12 = [5e-7, 0.0])
    @test_throws ArgumentError MetaVcovBivariate([1e-8 5e-7; 5e-7 1e-8])
    # Same verdict at every scale: an indefinite block scaled down stays refused,
    # a valid one scaled down stays accepted.
    for s in (1.0, 1e-6, 1e-12, 1e-100, 1e-200)
        @test_throws ArgumentError meta_vcov_bivariate([s], [s]; cov12 = 1.01 * s)
        V = meta_vcov_bivariate([s], [4s]; cov12 = 0.999 * 2s)
        @test V.cov12 == [0.999 * 2s]
    end
    # Unchanged: valid blocks, including sampling correlation exactly +/-1.
    for r in (-1.0, -0.5, 0.0, 0.5, 1.0)
        V = meta_vcov_bivariate([0.01, 1e-9, 3.0], [0.02, 4e-9, 7.0]; cor12 = r)
        @test V.cov12 ≈ r .* sqrt.([0.01, 1e-9, 3.0] .* [0.02, 4e-9, 7.0])
    end
    @test meta_vcov_bivariate([0.01], [0.04]; cov12 = 0.02).cov12 == [0.02]
    @test meta_vcov_bivariate([0.01], [0.04]; cov12 = -0.02).cov12 == [-0.02]
    @test_throws ArgumentError meta_vcov_bivariate([0.01], [0.04]; cov12 = 0.0201)
end
