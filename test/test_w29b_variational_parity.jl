using Test
using DRModels

@testset "Beta VA preserves small log-density differences at high precision" begin
    # At η = 0 the drmTMB mean adjustment leaves μ = 1/2 exactly.
    # The normalizer cancels in the ratio of two symmetric Beta densities.
    φ = 1e13
    function score(y)
        ly, lq = [log(y)], [log1p(-y)]
        DRModels._beta_group_kernel(0.0, [0.0], ly, lq, φ) +
            DRModels._beta_group_const(ly, lq, φ)
    end
    center = score(0.5)
    for y in (0.4999999, 0.5000001, 0.5000003)
        expected = (φ / 2 - 1) * log1p(-4 * (y - 0.5)^2)
        @test score(y) - center ≈ expected atol = 1e-8
    end
end
