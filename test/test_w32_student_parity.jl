using DRModels
using Test
using ForwardDiff

@testset "Student log density when the squared residual overflows" begin
    lp = DRModels._student_logpdf_std
    # R stats::dt(1e200, df = 2 + exp(eta), log = TRUE)
    for (eta, ref) in ((0.0, -1840.8717386675239),
                       (7.0, -502550.98496107518),
                       (8.0, -1362227.522219999),
                       (40.0, -1.036912159691292e20),
                       (700.0, -1.1208990285665693e306))
        @test lp(1e200, eta) ≈ ref rtol=2e-13
        @test lp(-1e200, eta) == lp(1e200, eta)
    end

    # At large z, d log f / dz tends to -(nu + 1)/z.
    for eta in (0.0, 8.0)
        slope = ForwardDiff.derivative(z -> lp(z, eta), 1e200)
        @test slope * 1e200 ≈ -(3 + exp(eta)) rtol=1e-12
        @test isfinite(ForwardDiff.derivative(e -> lp(1e200, e), eta))
    end

    # Around z² ≈ ν both exceed Float64 range. The O(1) normalising
    # constant is smaller than one ulp of the log density here.
    for eta in (709.9, 710.5)
        nu = 2 + exp(BigFloat(eta))
        ref = -(nu + 1) / 2 * log1p(BigFloat(1.5e154)^2 / nu)
        @test lp(1.5e154, eta) ≈ Float64(ref) rtol=2e-13
    end
    # z² overflows, but half of it still fits in the Gaussian limit.
    @test lp(1.5e154, 800.0) ≈ -1.125e308 rtol=1e-14
    @test lp(1e200, 800.0) == -Inf
    @test lp(Inf, 8.0) == -Inf
    @test lp(-Inf, Inf) == -Inf
    @test lp(0.0, 0.0) ≈ log(2 / (π * sqrt(3)))
    @test lp(2.0, 800.0) ≈ -0.5 * log(2π) - 2
end
